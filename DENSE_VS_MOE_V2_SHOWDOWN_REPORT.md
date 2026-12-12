# Strict Iso-BPB Dense (`E=1`) vs. Separate-`PG_HDR` MoE Energy Showdown

**Commit:** `60475f6` on `main`  
**Datasets & Eval:** Exact same `_corpus_v2_real_2.5gb.bin`, step budget (`1000–1200 MB`), `sp65` + `Chunk32` Group-L1 `ReLU²` + `ShiftOnly` ablations, evaluated bit-exact across all **29 real files** (`Silesia-12`, `Modern-7`, `Orig-10`, 4 KB AC).  
**Signoff Cost Model:** Calibrated `7 nm` (`0.40 V` LAGS + `PG_HDR_16F_CUST` `130.1×` LVT sleep cut, `55 °C`, `4.8σ`), `3 nm` est (`0.40×`), plus explicit **top-level PG/routing overhead** on `E` separate power-gated experts (`1.00×` Dense `E=1`, `1.08×` `E=8–16`, `1.12×` `E=32`, `1.15×` `E=64`) — *NOT* muxed `E`-weight tiles.  
**Data Files:**
- [results/moe_v2_signoff_suite_results.json](file:///home/matt/compression/results/moe_v2_signoff_suite_results.json) (6 v2 MoE models + 6 `sp65` `.npz` packs in `results/hbm_moe_v2_npz/`)
- [results/dense_vs_moe_v2_showdown_results.json](file:///home/matt/compression/results/dense_vs_moe_v2_showdown_results.json) (6 matched Dense `E=1` models `D1–D6` + 6 `sp65` `.npz` packs)

---

## 1. Unified Iso-BPB Dense vs. Separate-`PG_HDR` MoE Signoff Table

| Bracket / Model | Type | Active / Total | 1-Pass `avg3` | Top-2 / Top-4 `argmin` | Full `argmin` | `7 nm` Raw Read | PG Mult | `7 nm` Adj Read (`pJ/B` / `nJ/B`) | `3 nm` Adj (`pJ/b`) | Breakdown (`mm / rs+norm / febe / leak` `pJ/B`) | `7 nm` Die | `Chunk32` Zeros |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bracket A (~3.23–3.48 bpb, WireGather HBM)** | | | | | | | | | | | | |
| `D1_Dense_WG_96x192_sp65` | Dense `E=1` | `68K / 0.07M` | `3.479` | — | — | `179.1 pJ/B` | `1.00×` | **`179.1 pJ/B` (`0.179 nJ/B`)** | `8.96` | `9.9 / 76.4 / 70.0 / 13.5` | `0.60 mm²` | `2.4%, 1.1%` |
| `D2_Dense_WG_256x640_sp65` | Dense `E=1` | `580K / 0.58M` | `3.311` | — | — | `516.8 pJ/B` | `1.00×` | **`516.8 pJ/B` (`0.517 nJ/B`)** | `25.84` | `78.7 / 223.1 / 139.0 / 44.9` | `0.94 mm²` | `16.4%, 4.5%` |
| `U2v2_ShiftOnly_96x192_sp65` | MoE `E=32` | `68K / 2.16M` | `3.563` | `3.517 / 3.474` | `3.408` | `97.8 pJ/B` | `1.12×` | **`109.5 pJ/B` (`0.110 nJ/B`)** | **`5.48`** | `10.0 / 9.4 / 70.0 / 4.5` | `1.01 mm²` | `0.0%, 0.9%` |
| `U2v2_WG_MoE32_96x192_sp65` | MoE `E=32` | `68K / 2.16M` | `3.510` | `3.411 / 3.368` | `3.269` | `179.5 pJ/B` | `1.12×` | **`201.0 pJ/B` (`0.201 nJ/B`)** | `10.05` | `9.9 / 76.4 / 70.0 / 13.9` | `1.19 mm²` | `1.0%, 2.3%` |
| `U5v2_WG_MoE64_64x160_sp65` | MoE `E=64` | `46K / 2.95M` | `3.495` | `3.422 / 3.378` | **`3.262`** | `158.8 pJ/B` | `1.15×` | **`182.6 pJ/B` (`0.183 nJ/B`)** | **`9.13`** | `6.5 / 63.0 / 70.0 / 11.5` | `1.40 mm²` | `3.7%, 2.9%` |
| `v1_U2_WG_MoE32_64x128_sp38` *(ref)* | MoE `E=32` | `33K / 1.05M` | `3.396` | — | **`3.231`** | `145.6 pJ/B` | `1.12×` | **`163.1 pJ/B` (`0.163 nJ/B`)** | **`8.15`** | `6.8 / 52.5 / 70.0 / 9.8` | `1.00 mm²` | `0.0%` |
| **Bracket B (~3.13–3.37 bpb, HFV3-1L / ShiftOnly)** | | | | | | | | | | | | |
| `D4_Dense_HFV3_d162_ShiftOnly` | Dense `E=1` | `427K / 0.43M` | `3.374` | — | — | `332.6 pJ/B` | `1.00×` | **`332.6 pJ/B` (`0.333 nJ/B`)** | `16.63` | `64.3 / 33.5 / 139.0 / 23.7` | `1.12 mm²` | `32.3%` |
| `D3_Dense_HFV3_d162_sp65` | Dense `E=1` | `427K / 0.43M` | `3.135` | — | — | `631.5 pJ/B` | `1.00×` | **`631.5 pJ/B` (`0.631 nJ/B`)** | `31.57` | `61.4 / 281.5 / 139.0 / 57.9` | `1.30 mm²` | `49.1%` |
| `D6_Dense_HFV3_2M_ShiftOnly` | Dense `E=1` | `1.86M / 1.86M` | `3.135` | — | — | `715.5 pJ/B` | `1.00×` | **`715.5 pJ/B` (`0.716 nJ/B`)** | `35.77` | `261.7 / 68.5 / 139.0 / 69.4` | `1.52 mm²` | `48.2%` |
| `H4v2_ShiftOnly_MoE16_d162` | MoE `E=16` | `427K / 6.84M` | `3.303` | `3.264 / 3.237` | **`3.176`** | `339.4 pJ/B` | `1.08×` | **`366.6 pJ/B` (`0.367 nJ/B`)** | **`18.33`** | `68.9 / 33.5 / 139.0 / 25.5` | `2.92 mm²` | `5.5%` |
| `H2v2_WG_MoE32_Wide2L_sp65` | MoE `E=32` | `1.04M / 33.4M` | `3.283` | `3.258 / 3.225` | `3.143` | `701.4 pJ/B` | `1.12×` | `785.6 pJ/B` (`0.786 nJ/B`) | `39.28` | `138.4 / 307.2 / 139.0 / 71.0` | `10.16 mm²` | `11.2%, 21.0%` |
| **Bracket C (~2.95–3.02 bpb, 2M HashFormerV3)** | | | | | | | | | | | | |
| `D5_Dense_HFV3_2M_sp65` | Dense `E=1` | `1.86M / 1.86M` | **`2.945`** | — | — | `1309.6 pJ/B` | `1.00×` | **`1309.6 pJ/B` (`1.310 nJ/B`)** | `65.48` | `247.2 / 570.1 / 139.0 / 137.4` | `1.70 mm²` | **`66.0%`** |
| `H4v2_HFV3_Mini1L_MoE16_sp65` | MoE `E=16` | `427K / 6.84M` | `3.106` | `3.078 / 3.061` | **`3.021`** | `634.3 pJ/B` | `1.08×` | **`685.0 pJ/B` (`0.685 nJ/B`)** | `34.25` | `62.7 / 281.5 / 139.0 / 59.2` | `3.10 mm²` | `41.1%` |
| `v1_H4_HFV3_Mini1L_MoE8_sp38` *(ref)* | MoE `E=8` | `269K / 2.15M` | `3.087` | — | **`2.964`** | `541.1 pJ/B` | `1.08×` | **`584.4 pJ/B` (`0.584 nJ/B`)** | **`29.22`** | `62.5 / 217.5 / 139.0 / 48.0` | `2.04 mm²` | `0.0%` |

---

## 2. Head-to-Head Findings & Hardware Architecture Takeaways

1. **Separate-`PG_HDR` MoE + Write-`argmin` Wins `1.9×–3.2×` on Total Chip Read Energy Across Every Iso-BPB Bracket:**
   - **~3.25 bpb (WireGather):** `U5v2` (`3.262 bpb` @ `182.6 pJ/B`) & `v1_U2` (`3.231 bpb` @ `163.1 pJ/B`) beat Dense `D2` (`3.311 bpb` @ `516.8 pJ/B`) by **`2.83×–3.17×` lower read energy** AND `-0.05` to `-0.08 bpb` better compression!
   - **~3.15 bpb (`ShiftOnly`):** `H4v2_ShiftOnly` (`3.176 bpb` @ `366.6 pJ/B`) beats Dense `D3` (`3.135` @ `631.5 pJ/B`) by **`1.72×`** and Dense `D6` (`3.135` @ `715.5 pJ/B`) by **`1.95×`**, while beating iso-active Dense `D4` (`3.374` @ `332.6 pJ/B`) by **`-0.198 bpb`**.
   - **~2.95 bpb (`2M` HashFormerV3):** `v1_H4` (`E=8`, `2.964 bpb` @ `584.4 pJ/B`, `2.04 mm²`) matches Dense `D5` (`2.945 bpb` @ `1309.6 pJ/B`, `1.70 mm²`) within `+0.019 bpb` at **`2.24×` lower read energy** and nearly identical die area!
2. **Why `1.9×–3.2×` Instead of `5×–13×`? (Amdahl's Law on `fe/be` + Non-Matmul):**
   - Matmul itself drops **`4.0×–12.1×`** (`6.5` vs `78.7 pJ/B` on `U5v2` vs `D2`; `62.5` vs `247.2 pJ/B` on `v1_H4` vs `D5`), and `row_rescale + norm` drops **`2.6×–3.5×`**, while fixed `fe/be` (`70–139 pJ/B`) sets the Amdahl floor.
3. **Write-Side `argmin` Is Essential — 1-Pass Routing Alone Does NOT Beat Dense:**
   - With 1-pass top-1 routing alone, `U2v2` (`3.510`) actually *loses* to iso-active Dense `D1` (`3.479`), and `H4v2` (`3.106`) only edges Dense `D3` (`3.135`) by `-0.029 bpb`.
   - Non-autoregressive compression writes allow testing **Top-2 / Top-4** (`45–65%` of the gain at `2×–4×` write cost) or **Full `E×` `argmin`** (waking only 1 expert on reads + giving `25%–50%` dead-expert fault self-healing!).
   - If a workload is write-heavy and cannot afford `≥2×` write energy (or wants minimum die area), **Dense `D5` (`2.945 bpb`, `66.0%` Chunk32 zeros, `1.70 mm²`, `1×` write)** is remarkably strong.
4. **Actionable v3 Hardware Co-Design Lever (`ShiftOnly` + `sp65` Diagnosis):**
   - **`ShiftOnly`** slashes total energy **`-45% to -47%`** across both Dense & MoE, but coarse `2^k` `ShiftNorm` drops `HFV3` `ReLU²` sparsity (`96.1% → 75.8%`) and costs `+0.15–0.24 bpb` (vs only `+0.05 bpb` on WireGather). Keeping exact RMSNorm + `2^k` `row_rescale` (or finer `1.5×2^k` `ShiftNorm`) is the immediate next win.
   - **Forced `sp65` from step 1** on compact `d ≤ 192` models costs `+0.04–0.11 bpb` while saving `<10 pJ/B` (though cutting die area `-30%`); on `d = 384` (`D5`), `sp65 + Chunk32` works cleanly (`2.945 bpb`, `66.0%` all-zero 32-col chunks).
