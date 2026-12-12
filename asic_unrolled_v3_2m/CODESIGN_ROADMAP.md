# Macro–Flow–Network Co-Design Roadmap (`2.1M_Zybo_V3_A4` Unrolled `ASAP7 7 nm` Full Flow)

> **Goal:** Prove out every component of our real trained **`2.1M_Zybo_V3_A4`** (`HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt`, `2,032,128` trits, `3.025 bpb` avg3, beats `zstd -19`) in a **real hierarchical full-chip `ASAP7 7 nm` OpenROAD P&R + STA + VCD power flow** — AND systematically benchmark every Macro–Flow–Network co-design lever in post-P&R silicon numbers!

---

## Phase 1 — Clean Synchronous Full-Chip Baseline (`ASAP7 7 nm`, Real Trained Weights)
1. **Bit-Exact Unrolled CSE Compiler (`compile_unrolled_v3.py`):** Zero-ROM hardwired `PreSum2` CSE + narrow balanced binary adder trees for all 15 matrices (`226` tiles, `2,032,128` trits → `915,782` adders = `0.451` adders/param; `w2` verified `UINT3` with `95.3–95.8%` exact zeros on `dickens`).
2. **Bit-Exact Verilator Verification (`verify_hardened_tiles.py`):** Zero mismatches across all representative Bit-Parallel & Bit-Serial `A4`/`UINT3` tiles on real `silesia/dickens` activation traces.
3. **Real `Yosys → OpenROAD (ASAP7 7 nm)` Tile Hardening:** Synthesize, place, global-route, RC-extract, OpenSTA-time, and real-VCD-power-characterize all 8 matrix tile classes (`rec_k/v/out`, `qv`, `outp`, `w1`, `w2_u3`, `head`) + emit real `.lef`/`.lib` hard macros.
4. **Real `Yosys → OpenROAD (ASAP7 7 nm)` Non-Matmul Block Hardening:** Harden every non-matmul block (`RMSNorm/SubLN 288 & 1104`, `Conv+SiLU+MinGRU 288`, `ReLU²+Quant 1104`, `HashSRAM Ctrl`, `Copy4H Ctrl`, `CopyGate+Scatter`, `Exp+BitTree+AC`, `BigramEmb Ctrl`) + calibrated `ASAP7` SRAM/ROM `.lef`/`.lib` macros.
5. **Real Top-Level Full-Chip Hierarchical OpenROAD P&R (`hashformer_v3_2m_unrolled_top`):** Place & route all `~256` physical hard macros + inter-block pipeline registers together in OpenROAD (`ASAP7 7 nm`) to get **true full-chip `mm²`, routing overflow, `Fmax`, `MB/s`, `W`, and `nJ/byte`**!

---

## Phase 2 — Macro–Flow–Network Co-Design Optimizations (Measured in Real Post-P&R `ASAP7`)
Every lever below is captured and tracked for apples-to-apples post-P&R evaluation against the Phase 1 baseline:

1. **Zero-Cost Channel / Column Clustering & Permutation (`k = 2, 4, 8`)** *(Network ↔ Flow ↔ Macro)*:
   - Exact mathematical isomorphism (`0.000 bpb` loss!): permute hidden channels to maximize `PreSum2` / `PreSum4` / `B=8` CSE overlap AND group high-sparsity `w2` channels into contiguous blocks for shorter wires + cleaner zero-gating!
2. **Bit-Serial `A4` / `UINT3` (`4` cycles/tok, `4×` fewer wires!)** *(Network ↔ Macro ↔ Flow)*:
   - Direct post-P&R comparison of Bit-Parallel vs. Bit-Serial `A4` (`hmacro_L0_w1_bitser`, `hmacro_L0_w2_bitser`) on wirelength, congestion, die area, `Fmax`, and `fJ/MAC`.
3. **Heterogeneous Multi-Scale Custom Macros (`CLASS CORE` 0-halo + `CLASS BLOCK`)** *(Macro ↔ Flow)*:
   - Combine `PreSum2` CSE cores, custom `28T` CSA accumulator cores (eliminating 65–73% std-cell glue!), `iso_gate` sparse-input isolation for `w2` (`96%` zeros), and `M4` StrongARM blocks (`k ∈ {2,3,4,6,8}`) chosen per-slice of the *same* dot product.
4. **Higher-Arity CSE (`PreSum3` / `PreSum4` / Mailman `B=4,8`) vs. Wire Fanout Tradeoff** *(Flow ↔ Macro)*:
   - Measure where deeper CSE stops saving area/energy once routing congestion (Rent's rule) dominates in OpenROAD.
5. **Epoch-3 Hardware-Aware Network Co-Design** *(Network ↔ Silicon)*:
   - Trained weight sparsity (`39% → 65%` structured/block-local zeros), `A4` internal bit-flip minimization, static gain/stuck-at-trit tolerance, and `0.45 V`/SEU Gray4 resilience — fed directly into the exact same OpenROAD + VCD flow.
6. **Deferred `LAGS` Locally-Async Macro Review** *(see [ASYNC_LAGS_MACRO_IDEAS.md](file:///home/matt/compression/ASYNC_LAGS_MACRO_IDEAS.md))*:
   - Only evaluated *after* the clean synchronous full-chip baseline and co-design levers above are verified end-to-end.
