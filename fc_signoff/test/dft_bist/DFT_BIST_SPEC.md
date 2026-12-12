# DFT, BIST, & Spare-Row/Tile Repair Verification Specification (`HashFormerV3 2.1M_Zybo_V3_A4`, ASAP7 7 nm)

**Owner:** `compression-test` (pane `%432`)
**Scope:** Manufacturing test, sub-Vt `V_min` screening (`0.34 V .. 0.70 V`), and waferscale / yield defect repair for the unrolled 2.03M-trit ASIC (226 hardwired weight tiles + 5 always-on `8T SRAM` banks + `ROM_emb_288`).

---

## 1. Architectural Objectives & Area Overhead Budget

| Mechanism | Target Domain | Fault Model Covered | Area Overhead | Test Time @ 100 MHz |
|---|---|---|---:|---:|
| **Tile-BIST (LFSR + MISR-32)** | All 226 unrolled matvec tiles + non-matmul LAGS islands | Stuck-at-0/1, bridge, sub-Vt path delay (`V_min` speed-binning) | **0.42%** (~`9,100 µm²` total: 1 shared 64b LFSR + 15 group MISR-32) | `< 12 µs` (`1,024` pseudo-random patterns) |
| **SRAM MBIST (March C-)** | `SRAM8T_hash_L0/L1`, `SRAM8T_cm_L0/L1`, `SRAM8T_copy4h` | SAF, TF, AF, CFin, CFid, weak-cell sub-Vt read/write failure | **0.28%** (1 shared always-on `RVT` March C- FSM + comparator) | `< 180 µs` (all 5 banks in parallel) |
| **Via-ROM CRC-32 BIST** | `ROM_emb_288` (`26 KB`) + scalar LUT/gamma ROMs | Via open/short defects in `M1/V1/V2` ROM programming | **0.05%** (reuses Tile-BIST MISR-32) | `< 35 µs` |
| **SRAM Spare-Row Redundancy** | `2` spare rows per subarray across all 5 `8T SRAM` banks | Single/double defective wordlines or weak 8T bitcells | **0.39%** (`2/512` rows + 2× 9-bit fuse comparator/head) | Zero runtime latency penalty |
| **Tile Spare-Row / Chunk Bypass** | Redundant programmable row/chunk repair slice per matrix group | Defective hardwired adder row or weak sub-Vt tile row | **1.10%** (1 configurable spare ternary row per 32-row tile group) | Zero throughput penalty |

**Total DFT + BIST + Repair Area Overhead:** **`~2.24%`** of die area (`~0.049 mm²` out of `2.18 mm²`), with **zero critical-path penalty** on normal LAGS operation (BIST muxes sit outside the inner Wallace CSA tree at island input boundaries).

---

## 2. Tile-BIST & Sub-Vt `V_min` Screening Protocol

1. **Test Activation:** Assert `bist_en = 1`, `bist_mode = 2'b00` (Tile-BIST) or `2'b11` (Full-Chip BIST), and `pg_force_wake = 1`.
2. **Pattern Generation:** A shared 32-bit maximal-length Galois LFSR (`x^32 + x^22 + x^2 + x + 1`, seed `32'hACE1_2032`) drives deterministic `A4` (`INT4`) / `UINT3` activation vectors and `chunk_nz` masks into all 15 unrolled matrix groups in parallel (including both `b1_wave_mode = 0` and `b1_wave_mode = 1`).
3. **Response Compaction:** Each matrix group folds its tile outputs into a 32-bit Multiple-Input Signature Register (`MISR-32`, polynomial `0x8020_0003`) over `N = 256` (or `1024`) cycles.
4. **Speed-Binning / `V_min` Shmoo:** Step `VDD` down (`0.70 V -> 0.45 V -> 0.40 V -> 0.34 V`) and compare `bist_signature` against the golden silicon signature. Any delay failure in a LAGS island causes either a MISR signature mismatch or a watchdog timeout (`bist_fail = 1`), immediately localizing the failing island/row!

---

## 3. SRAM MBIST (March C-) & Automatic Built-In Self-Repair (BISR)

1. **March C- Sequence (6 passes, `10N` operations):**
   - `M0`: `⇑(w0)` (ascending write `0`)
   - `M1`: `⇑(r0, w1)` (ascending read `0`, write `1`)
   - `M2`: `⇑(r1, w0)` (ascending read `1`, write `0`)
   - `M3`: `⇓(r0, w1)` (descending read `0`, write `1`)
   - `M4`: `⇓(r1, w0)` (descending read `1`, write `0`)
   - `M5`: `⇓(r0)` (descending verify `0`)
2. **Built-In Self-Repair (BISR) Allocation:**
   - Whenever `r0` or `r1` mismatches in subarray `h` at wordline `addr`, the BISR controller captures `(bank_id, head, addr)` into the next available spare slot (`slot 0` or `slot 1` of the 2 spare rows/subarray) via `repair_wr_en`.
   - If `> 2` distinct rows fail in one subarray, `bisr_unrepairable = 1` (`bist_fail = 1`).
   - Re-running March C- after BISR allocation confirms `0` errors across the repaired address space!

---

## 4. Tile Spare-Row Repair & Bit-Exact Lossless Preservation

- Because `HashFormerV3` is a **lossless arithmetic compressor**, ANY single-bit error in any of the 226 hardwired tiles corrupts the predicted probability distribution and breaks exact bitstream compatibility between encoder and decoder!
- Therefore, tile repair MUST be **100% bit-exact** (zero approximation):
  - Each matrix bank includes a tiny scan/eFuse-configurable **spare-row engine** (`spare_row_w_trits[K]` + `fault_row_id` + `repair_en`) storing the exact ternary weight row for up to `R_spare = 2` defective rows per matrix group.
  - When `repair_en == 1` and row `r == fault_row_id`, the output mux substitutes the exact spare-row dot-product `y_spare` in place of the faulty hardwired tile row `y_main[r]`.
  - **Verification Proof (`run_dft_bist_repair.py`):** We inject real stuck-at-0, stuck-at-1, and weak-cell faults into BOTH `SRAM8T` arrays AND real `hmacro_L0_w2_W` tile rows, prove **100% fault detection** by Tile-BIST & March C- MBIST, program the BISR/spare-row repair map, and verify **0 bit errors** on both the repaired tile outputs AND full end-to-end **lossless compression + decompression**!
