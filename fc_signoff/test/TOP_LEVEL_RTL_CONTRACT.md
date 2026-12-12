# Top-Level RTL Port, Bus, LAGS, PG, & Tap Contract (`hashformer_v3_2m_unrolled_top`)

**Owner:** `compression-test` (pane `%432`) & `compression-fc` (pane `%430`)
**Target Chip:** `HashFormerV3 2.1M_Zybo_V3_A4` Unrolled Full-Chip ASIC (ASAP7 7 nm, `2,032,128` hardwired ternary weights, `226` unique tiles, `B=8` interleaved streams, `A4`/`UINT3` activations, zero weight ROM)
**Machine-Readable Spec:** [top_level_contract.json](file:///home/matt/compression/fc_signoff/test/top_level_contract.json)

---

## 1. Top-Level Module Interface (`hashformer_v3_2m_unrolled_top`)

```systemverilog
module hashformer_v3_2m_unrolled_top #(
    parameter int N_STREAMS = 8,
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    // Clock & Reset (clk_sys used for sync boundary / BIST / AC; LAGS islands self-timed internally)
    input  logic        clk,
    input  logic        rst_n,

    // Operating Mode & Power-Gating Controls
    input  logic        b1_wave_mode,    // 0 = B=8 pipelined LAGS; 1 = B=1 transparent wave-bypass
    input  logic        pg_ctrl_en,      // 1 = enable automatic PG_HDR_16F_CUST island sleep between bursts
    input  logic        pg_force_wake,   // 1 = force all switched VVDD islands awake (debug/DFT)
    output logic [15:0] pg_island_awake, // 1 bit per power-gated LAGS island domain

    // Multi-Stream Block Control (up to B=8 independent interleaved streams)
    input  logic [2:0]  stream_id,       // Active stream index [0..N_STREAMS-1]
    input  logic        mode_decode,     // 0 = compress, 1 = decompress
    input  logic        blk_start,       // 1-cycle pulse to start block on `stream_id`
    input  logic [12:0] blk_len,         // Block length in bytes (1..4096)
    output logic        blk_busy,        // Active stream busy
    output logic        blk_done,        // 1-cycle pulse when block completes on active stream

    // Raw Byte Stream Interface (input in encode mode, output in decode mode)
    input  logic        raw_in_valid,
    output logic        raw_in_ready,
    input  logic [7:0]  raw_in_byte,

    output logic        raw_out_valid,
    output logic [7:0]  raw_out_byte,

    // Compressed Arithmetic-Coder Bitstream Interface (1 bit/cycle)
    output logic        bs_out_valid,
    output logic        bs_out_bit,
    output logic        bs_in_req,
    input  logic        bs_in_bit,

    // DFT / BIST / Spare-Row & Tile-Repair Interface
    input  logic        bist_en,         // 1 = enter BIST mode (Tile-LFSR/MISR + SRAM MBIST)
    input  logic [1:0]  bist_mode,       // 00=tile_bist, 01=sram_mbist, 10=rom_crc, 11=full_chip_bist
    output logic        bist_done,
    output logic        bist_fail,
    output logic [31:0] bist_signature,  // Golden MISR/CRC-32 signature
    input  logic        repair_wr_en,    // Program eFuse/scan spare-row/chunk repair map
    input  logic [7:0]  repair_bank_id,  // Target SRAM bank or tile group ID
    input  logic [9:0]  repair_fault_addr,
    input  logic [1:0]  repair_spare_slot,

    // Verification Observation Port (fires once per byte after Copy4H scatter-add)
    output logic        dbg_logits_valid,
    output logic [2:0]  dbg_stream_id,
    output logic [12:0] dbg_byte_idx,
    output logic signed [15:0] dbg_logits [0:255]
);
```

---

## 2. Exact Inter-Macro Bus Contract (All 39 Hardened Macros + 40 Verification Tap Points)

| # | Macro Name | Category | Tiles / Geometry | Input Bus | Output Bus | Fixed-Point Format |
|---:|---|---|---|---|---|---|
| 0 | `ROM_emb_288` | Via-ROM (`RVT` AO) | `26 KB` (`emb` INT6 + `bi_emb` INT4 + scales + BOS) | `tok[8:0], bi_idx[7:0], ch[8:0]` | `emb_w[71:0], bi_w[71:0], bos[15:0]` | `INT6`/`INT4` + `UQ1.15` |
| 1 | `EMB_ctrl` | Embedding TDM-4 | `9 × blk_bigram_emb_32` | `tok[8:0], stream_id[2:0]` | `h0[287:0][23:0]` | `Q16.8` (`INT24`) |
| 2 | `RN_L0_nrec` | RMSNorm LAGS | `9 × blk_rmsnorm_lags + rsqrt` | `h0[287:0][23:0]` | `L0_nrec[287:0][15:0]` | `Q9.7` (`INT16`) |
| 3 | `CM_L0` | Conv+SiLU+MinGRU | `18 × blk_conv_mingru_lags` | `L0_nrec, rk, rv` | `L0_hc[287:0][15:0]`, `L0_hr[287:0][15:0]` | `Q8.8` (`INT16`) |
| 4 | `SRAM8T_cm_L0` | `8T SRAM` (`RVT` AO) | `8 × 8 Kb` (`64 Kb` + spare rows) | `1R1W (stream_id, ch, conv/h state)` | `conv_taps + h_mingru[23:0]` | `Q4.4` + `UQ8.16` |
| 5 | `M_L0_rec_k` | Unrolled Matvec+RS | `9 × 32×288` (`tile_L0_rec_k_r*_c0`) | `a4_hc[287:0][3:0]` (`1152b`) + `scale_q` | `L0_rk[287:0][23:0]` (+ bias) | `INT4 -> Q16.8` |
| 6 | `M_L0_rec_v` | Unrolled Matvec+RS | `9 × 32×288` (`tile_L0_rec_v_r*_c0`) | `a4_hc[287:0][3:0]` (`1152b`) + `scale_q` | `L0_rv[287:0][23:0]` | `INT4 -> Q16.8` |
| 7 | `RN_L0_nrecmid` | SubLN LAGS | `9 × blk_rmsnorm_lags + rsqrt` | `L0_hr[287:0][15:0]` | `L0_nrecmid[287:0][15:0]` | `Q9.7` (`INT16`) |
| 8 | `M_L0_rec_out` | Unrolled Matvec+RS | `9 × 32×288` (`tile_L0_rec_out_r*_c0`) | `a4_hrm[287:0][3:0]` (`1152b`) + `scale_q` | `L0_hmid[287:0][23:0]` (resid add) | `INT4 -> Q16.8` |
| 9 | `RN_L0_npar` | RMSNorm LAGS | `9 × blk_rmsnorm_lags + rsqrt` | `L0_hmid[287:0][23:0]` | `L0_npar[287:0][15:0]` | `Q9.7` (`INT16`) |
| 10 | `M_L0_qv` | Unrolled Matvec (sign) | `7 × (32/8)×288` (`tile_L0_qv_r*_c0`) | `a4_npar[287:0][3:0]` (`1152b`) + `scale_q` | `q_addr[7:0][8:0], v_bits[7:0][15:0]` | `INT4 -> 200b sign` |
| 11 | `HC_L0` | Hash Ctrl 8H | `blk_hash_ctrl_8h` | `q_addr[7:0][8:0], v_bits[7:0][15:0]` | `L0_ysc[127:0][15:0]` | `Q4.12` (`INT16`) |
| 12 | `SRAM8T_hash_L0` | `8T SRAM` (`RVT` AO) | `8 × 16 Kb` (`128 Kb` + spare rows) | `1R1W (stream, head, addr[8:0], v[15:0])` | `hit_mask[7:0], val_out[7:0][15:0]` | `16b` binary vals |
| 13 | `M_L0_outp` | Unrolled Matvec+RS | `4 × 72×128` (`tile_L0_outp_r*_c0`) | `a4_ysc[127:0][3:0]` (`512b`) + `scale_q` | `L0_ao[287:0][23:0]` | `INT4 -> Q16.8` |
| 14 | `M_L0_w1` | Unrolled Matvec+RS | `35 × (32/16)×288` (`tile_L0_w1_r*_c0`) | `a4_npar[287:0][3:0]` (`1152b`) + `scale_q` | `L0_u[1103:0][23:0]` | `INT4 -> Q16.8` |
| 15 | `R2_L0` | ReLU² LAGS | `35 × blk_relu2_lags` | `L0_u[1103:0][23:0]` | `L0_r2[1103:0][23:0]` + `L0_chunk_nz[35:0]` | `Q18.6` (`INT24`) |
| 16 | `RN_L0_nffmid` | SubLN LAGS | `35 × blk_rmsnorm_lags + rsqrt` | `L0_r2[1103:0][23:0]` | `L0_fm[1103:0][15:0]` | `Q9.7` (`INT16`, `>=0`) |
| 17 | `M_L0_w2_u3` | Unrolled UINT3+Skip | `36 × 32×276` (`tile_L0_w2_r*_c*`) | `u3_fm[1103:0][2:0]` (`3312b`) + `chunk_nz[35:0]` | `L0_ff[287:0][23:0]` -> `L0_hout` | `UINT3 -> Q16.8` |
| 18–32 | `RN_L1_*`, `CM_L1`, `SRAM8T_cm_L1`, `M_L1_*`, `HC_L1`, `SRAM8T_hash_L1`, `R2_L1` | Layer 1 Mirror | Identical geometry to Layer 0 (`109` tiles) | `L0_hout[287:0][23:0]` | `L1_hout[287:0][23:0]` + `L1_npar` | Same as Layer 0 |
| 33 | `RN_final` | RMSNorm LAGS | `9 × blk_rmsnorm_lags + rsqrt` | `L1_hout[287:0][23:0]` | `fn[287:0][15:0]` | `Q9.7` (`INT16`) |
| 34 | `M_head` | Unrolled Matvec+RS | `8 × 32×288` (`tile_head_r*_c0`) | `a4_fn[287:0][3:0]` (`1152b`) + `scale_q` | `head_logits[255:0][15:0]` | `INT4 -> Q8.8` |
| 35 | `COPY_gate` | Copy Gate + Ctrl | `9 × blk_copy_gate_8x32 + copy4h_ctrl` | `L1_npar[287:0][15:0], tok[8:0]` | `copy_alpha[7:0][15:0], pred_b[7:0][7:0], hit[7:0]` | `Q8.8` (`INT16`) |
| 36 | `SRAM8T_copy4h` | `8T SRAM` (`RVT` AO) | `8 × 2 Kb` (`16 Kb` or `4H × 2-way LRU` + spare rows) | `1R1W (stream, 4H n-gram addr/tag)` | `pred_byte[7:0][7:0], hit_mask[7:0]` | `34b` 2-way LRU word |
| 37 | `COPY_SCATTER` | Logit Scatter-Add | `8-way saturating Q8.8 add` | `head_logits[255:0], copy_alpha, pred_b, hit` | `final_logits[255:0][15:0]` | `Q8.8` (`INT16`) |
| 38 | `EXP_AC_top` | Softmax Exp + AC | `eval_exp_uq18 + 8-lvl bit-tree + binary_ac_codec` | `final_logits[255:0][15:0], raw_byte / bs_in` | `bs_out_bit / raw_out_byte` | `UQ0.18 -> 23b/14b AC` |

*(Plus inter-stage `a4` quantization boundaries gives 40 canonical golden tap checkpoints verified bit-for-bit in `vectors/`.)*

---

## 3. LAGS 4-Phase Bundled-Data, `b1_wave_mode`, `chunk_nz`, & `PG_HDR` Protocol Contract

### 3.1 LAGS 4-Phase Bundled-Data Handshake (Island-to-Island)
- **Signals:** Upstream `(req_in, ack_out, data_in, bit_start, bit_is_sign, chunk_nz)`, Downstream `(req_out, ack_in, data_out)`.
- **Strict 4-Phase Protocol Order (checked by formal/SVA monitor):**
  1. Upstream asserts `req_in = 1` with stable `data_in` (must remain stable until `ack_out = 1`).
  2. Island evaluates (`evalb_s1 = ~(rst_n & req_in)`), asserts `ack_out = 1` once Stage-1 completion (`done_s1`) and downstream readiness (`~req_out`) agree via `LAGS_CELEM_1F_CUST`.
  3. Upstream deasserts `req_in = 0` (`RTZ`). Island completes Stage-2 (`CCA_BIT_RTZ_1F_CUST` + C-tree `done_s2`) and asserts `req_out = 1` with valid `data_out`.
  4. Downstream latches `data_out` and asserts `ack_in = 1`. Island returns `req_out = 0` (and `ack_out = 0` once `req_in == 0`). Downstream deasserts `ack_in = 0`.
- **`b1_wave_mode`:**
  - `0` (`B=8` pipelined): `lat1_clk = ~s1_fire` (Stage-1 `LAT_H` closes during Stage-2 eval, holding 2 waves simultaneously).
  - `1` (`B=1` single-stream): `lat1_clk = (~s1_fire) | b1_wave_mode = 1` (Stage-1 `LAT_H` held transparent for zero-bubble wave-flow; upstream must wait for `req_out` / downstream `ack_in` before launching next wave).

### 3.2 `blk_relu2_lags -> w2_v5_lags_chunk32_skip` `chunk_nz` Contract
- `blk_relu2_lags` emits `lane_nz[7:0]` and `chunk_nz` (`|lane_nz`) per 8-lane TDM-4 slice; 4 slices aggregate into one 32-column chunk bit (`chunk_nz[g]` for `g = 0..8` per `32×276` tile, `36` chunks total across `D_FF = 1104`).
- Inside `w2_v5_lags_chunk32_skip`:
  - `x_g[c] = x_bit_vec[c] & chunk_nz[c / 32]` gates both `+1` and `-1` Wallace popcount trees to literal zero when `chunk_nz[g] == 0`.
  - `any_chunk_nz = |chunk_nz[8:0]`; when `any_chunk_nz == 0` (100% all-zero bit-plane!), `all_zero_skip = 1` bypasses the 6-stage `FA24_2F_CUST` matched-delay monitor in 1 gate while preserving exact Stage-2 `+14` folded-bias accumulation!

### 3.3 `PG_HDR_16F_CUST` Sleep / Isolation / Wake Contract
- **Always-On (`VDD`, `RVT`):** All 5 `SRAM8T` banks, `ROM_emb_288`, `PG_HDR_16F_CUST` switch headers, `pg_island_ctrl` FSM, and isolation clamps (`ISO_AND` / `ISO_OR`).
- **Switched (`VVDD`, `LVT`/`SLVT`):** Matvec tiles and combinational/latch LAGS islands.
- **Strict Power-Down Sequence:**
  1. Quiesce upstream (`req_in == 0`, `ack_out == 0`, `req_out == 0`, `ack_in == 0`, island pipeline empty).
  2. Assert `iso_en = 1` (clamps all switched outputs including `req_out`/`ack_out` to `0` so downstream always-on/awake islands never see `X`).
  3. Assert `pg_sleep = 1` (`PG_HDR_16F_CUST.SLEEP = 1` cuts `VVDD`, cutting leakage `130×` LVT / `1060×` SLVT; `SRAM8T` on always-on `VDD` retains 100% state!).
- **Strict Wake-Up Sequence:**
  1. Deassert `pg_sleep = 0` (`PG_HDR_16F_CUST.SLEEP = 0` charges `VVDD`).
  2. Wait for `wake_ack = 1` (`VVDD >= 0.95 * VDD`, e.g. `~2–12 ns` @ `0.40–0.70 V` modeled by `PG_HDR_16F_CUST` daisy-chain wake detector).
  3. Pulse local `island_rst_n = 0 -> 1` while `iso_en = 1` so LAGS C-elements and latches initialize cleanly to `0` (zero `X`).
  4. Deassert `iso_en = 0` and resume normal `req_in` token flow!
