# Handoff Brief: Zybo Z7-20 (`XC7Z020`) 100%-On-Chip-BRAM FPGA Implementation of `HashFormerV3` (`2.1M_Zybo_V3_A4`)

> **Status (VERIFIED BIT-EXACT RTL + XC7Z020 SYNTHESIS — Dec 1, 2026):** Complete end-to-end SystemVerilog RTL for **`2.1M_Zybo_V3_A4`** ([HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt](file:///home/matt/compression/results/HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt)) has passed **100% bit-exact Verilator 5.055 cosim** on a full **4,096 B `silesia/dickens` block** (`0 / 16,384` logit mismatches, `0 / 1,313` compressed bitstream byte diffs = `2.5723 bpb`, `0 / 4,096` lossless autoregressive hardware decode diffs!) AND **Yosys 0.71 (`yosys -m slang` + `synth_xilinx -family xc7`) synthesis** confirming 100%-on-chip fit on Digilent Zybo Z7-20 (`XC7Z020`).

## 1. Target Hardware (`xc7z020clg400-1`, Digilent Zybo Z7-20)
- **LUT6s:** `53,200` | **FFs:** `106,400` | **DSP48E1:** `220` (`0` DSPs for ternary matmuls & `0` DSPs for FFN!)
- **Block RAM (`RAMB36E1`):** **`140` tiles (`630 KB`)** — `512 × 72b` (`9 B/word`), `1024 × 36b`, or `2 × RAMB18E1` (`1024 × 18b`).
- **Target Clock:** `100–150 MHz`, **100% On-Chip BRAM, Zero DDR3**.

---

## 2. Locked Canonical Zybo Spec: `2.1M_Zybo_V3_A4`
- **Model Config (`train_v3_canonical.py`):**
  - `d_model=288` (`12×24`, `3×96`), `n_layers=2` (`RecThenPar`), `n_heads=8` (`100%` Tied Keys — **NO `k_untied_proj`!**), `d_ff=1104` (`46×24` exact!) **`ReLU^2`**, `SubLN` (`n_rec_mid`, `n_ff_mid`), `act_bits=4` (**`A4` INT4 `[-7, +7]`**).
  - **Input Lookup:** `emb` (`257 × 288`) + multiplier-free **`BigramEmb`** (`256 × 288`, `idx = (131*x[t] + 17*x[t-1]) & 255`, `p1[0] = 0`).
  - **Inline SRAM (`24.5 KB` total/stream):**
    - `16.0 KB` Tied Hash SRAM (`2L × 8H × 512 × 16b`, shared `L0+L1` in `8 × RAMB18E1 (1024×18b)` = **`4` `RAMB36E1`/stream**, 1-cycle `8H` parallel!).
    - `8.5 KB` **`2-Way LRU Copy4H`** (`4H × 512 × 2W × 17b`, `n={2,3,4,6}`, `mix32` shift/add/XOR hash) in **`4 × RAMB36E1 (1024 × 36b)`** — **both ways read/written in 1 cycle AND `1024` depth holds `B <= 2` streams in the SAME `4` tiles!**
  - **Trit Count:** `2,032,128` trits (`0.38 MB` packed ROM, `2,938` matvec cycles on `720`-lane `16×72b`, `96` `RAMB36E1`).

### Verified On-Chip `RAMB36E1` Budget (`720`-Lane `16 × 72b`, Zero DDR3)
> [!IMPORTANT]
> **Critical BRAM36 Catch on `emb` + `BigramEmb`:** Storing BOTH `emb` (`256×288`) and `bi_emb` (`256×288`) at `INT8` takes `32` `RAMB36E1` (`143/140` — overflows Zybo by `3` tiles!). Quantizing `emb` to `INT6_row` (`12` tiles) and `bi_emb` to `INT4_row` (`8` tiles — matching `A4`!) fits **both `B=1` (`131/140`) AND `B=2` (`2×2048 B` parallel, `138/140`)** 100% on-chip!

| Component (`720`-Lane `16×72b`, `24×30` `INT4` lanes) | `B=1` (`emb6_bi4`) | `B=2` (`2×2048B`, `emb6_bi4`) | `B=2` (`emb4_bi4`) |
|---|---:|---:|---:|
| **Ternary Weights (`2.032M` trits, `16×6` `512×72b`)** | `96` (`18.8 KB` tail) | `96` | `96` |
| **Extra Scalar BRAM (compact scalars overflow)** | `3` | `3` | `3` |
| **`emb` (`256×288`) + `BigramEmb` (`256×288`)** | `12 + 8 = 20` | `12 + 8 = 20` | `8 + 8 = 16` |
| **Tied Hash SRAM (`16 KB`/stream, `1`-cyc `8H`)** | `4` | `8` | `8` |
| **`2-Way LRU Copy4H` (`4 × RAMB36E1 1024×36b`)** | `4` | **`4`** (same 4 tiles!) | **`4`** |
| **Conv Shift (`INT8`) + MinGRU (`24b`) + LUTs + FIFOs** | `4` | `7` | `7` |
| **TOTAL `RAMB36E1` USED (`<= 140`)** | **`131 / 140`** (`9` free) | **`138 / 140`** (`2` free) | **`134 / 140`** (`6` free) |
| **Est. `LUT6` (`53,200` budget, `A4` 20% narrower!)** | **`~14.3K` (`26.9%`)** | **`~14.8K` (`27.8%`)** | **`~14.8K` (`27.8%`)** |
| **Throughput @ `150 MHz` (Zero DDR3)** | **`43.4 KB/s`** | **`76.7 KB/s`** | **`76.7 KB/s`** |

*(Also fits `emb6_bi6` @ `B=1`: `135/140` `RAMB36E1`. We will measure exact bpb drift of `emb6_bi6` vs `emb6_bi4` vs `emb4_bi4` the moment `2.1M_Zybo_V3_A4.pt` finishes training!)*

---

## 3. Verified `HashFormerV3` Fixed-Point Datapath Spec (Locked!)
All verified bit-exact in [zybo_fpga_golden.py](file:///home/matt/compression/zybo_fpga_golden.py):
1. **`W1.58 × A4` (`INT4 [-7, +7]`) `BitLinearA`:** Per-token `xq = clamp(round(x * 7 / amax), -7, +7)`, zero-multiplier `INT4` ternary add/sub tree (`~9.5` LUT6/lane), scalar `gamma * (amax/7)` DSP48 rescale per output row.
2. **`ReLU^2` + `SubLN` FFN (`1104` hidden):** `u = w1(xp)` → `r = max(u, 0)` → `r^2` kept in **`INT24` (`Q16.8`, `±32,768`)** straight into `SubLN (n_ff_mid)` → `w2` (`97.5%` exact `A4==0` sparsity!). **ZERO `SiLU` LUTs & ZERO FFN gate multiplies!** *(Conv Stage 1 still uses the single shared `256`-entry `SiLU` LUT.)*
3. **SubLN-Safe Q-Formats:** `INT24` (`Q16.8`) residual `h`, `INT24` (`Q16.8`) pre-SubLN `ReLU^2`, `Q8.8` (`INT16`, `±128`) post-RMSNorm/SubLN, `Q5.11` (`INT16`, `±16`) RMSNorm/SubLN weights, `24`-bit `UQ8.16` MinGRU state `h` + `UQ0.16` `sigmoid` LUT on `[-16, +16]`.
4. **100% Tied Hash SRAM (`k == q`, NO `k_untied_proj`):** At `t >= 1`, write `SRAM[h][q_addr[t-1]] ← {1, v_bits[t]}` (current step `v_bits[t]` at previous step `q_addr[t-1]`), then read `q_addr[t]` with write-before-read forwarding. Sign threshold `>= 0` (`~msb`).
5. **`2-Way LRU Copy4H` (`n={2,3,4,6}`):**
   - `6`-byte token shift reg, `mix32(h, x) = h ^ (x + 32'h9e3779b9 + (h << 6) + (h >> 2))` (`0` multipliers).
   - Latch `{way1_prev, way0_prev}` (`34b`/head) from step `t-1`'s read so step `t` updates LRU in 1 cycle with **1R1W** (zero read-modify-write stall!).
   - `copy_gate` (`8 × 288` linear on last block's `n_par`, runs in parallel with Stage 2) → shared `Softplus` LUT → scatter-add `alpha[h, w]` into `logits[pred_b[h, w]]` on hit.
   - **Verified 100% bit-exact** vs. C `exact_byte_copy_nway` (`43.1%` any-way hit on `dickens`, `58.1%` on `samba`).
6. **`BigramEmb` (`256 × 288`):** `idx = ((x[t] << 7) + (x[t] << 1) + x[t] + (p1 << 4) + p1) & 255` (`p1[0] = 0`, `p1[t] = x[t-1]`; 0 multipliers!).
7. **Zero-Divider FPGA Binary AC (`23b` state / `14b` freq):** Fits in **1 `DSP48E1`** (`24u × 14u`), `>> 14` shift, `0` dividers in encoder or decoder (`value <= split` compare), `8` tiny serial divisions/byte (`~60` LUT6s) from `UQ0.18` `exp` LUT.

---

## 4. Verified Real-Checkpoint Quantization, Bit-Exact RTL Cosim & XC7Z020 Synthesis

### 4.1 Real Checkpoint Quantization Drift (`12 × 4 KB` blocks, [zybo_v3_a4_real_quant_eval.json](file:///home/matt/compression/results/zybo_v3_a4_real_quant_eval.json))
- **FP32 Baseline:** `CE = 2.2428`, `C_AC28 = 2.2516`, `FPGA_AC14(fp32) = 2.2518 bpb`
- **Exported Config (`V3_emb6_bi4`, `INT6` emb + `INT4` BigramEmb, `12b` gamma, `INT8` conv/copy_gate, `AC14`):** `CE = 2.2425 (-0.0002)`, **`AC = 2.2516 (+0.0000 bpb vs C_AC28!)`**
- **Exported ROM & Golden Vectors:** [export_zybo_v3_mem.py](file:///home/matt/compression/export_zybo_v3_mem.py) → `zybo_v3_export/mem/*.mem` (`16 × 3072 × 72b` weights, `emb_int6.mem`, `bi_emb_int4.mem`, all scalar & PWL LUT ROMs), [zybo_v3_schedule.svh](file:///home/matt/compression/zybo_v3_export/zybo_v3_schedule.svh), [golden_vectors_dickens_64b.json](file:///home/matt/compression/zybo_v3_export/golden_vectors_dickens_64b.json).

### 4.2 End-to-End Bit-Exact Verilator 5.055 RTL Cosim ([tb_zybo_v3.cpp](file:///home/matt/compression/rtl_zybo_v3/tb_zybo_v3.cpp))
All 9 SystemVerilog modules in `rtl_zybo_v3/` compiled cleanly with **0 errors / 0 latches** and verified on real `silesia/dickens` (`4096 B`):
- **64-Byte Logit Trace:** **`0 / 16,384` mismatches (`max_abs_err = 0`)** vs. golden fixed-point sim!
- **4,096-Byte Hardware Encode:** Emitted `10,497` bits = `1,313` payload bytes (`1,317 B` framed, **`2.5723 bpb`**) — **`0 / 1,313` byte diffs** vs. `dickens_4kb_ac_golden.hex`!
- **4,096-Byte Autoregressive Hardware Decode:** **`0 / 4,096` byte diffs (`100%` lossless bit-exact!)**
- **Cycle Count (current 1-lane scalar microcode):** `28,071` cycles/byte (`5.2 KB/s` @ `150 MHz`). Parallelizing the 3 serial scalar loops (4-wide `conv`, 4-wide `rmsnorm`/`quant`, 2-wide `bitlinear` rescale, overlapped `copy_gate`) cuts this ~5× to `~5,500` cycles/byte (`~27 KB/s` `B=1` / `~50+ KB/s` `B=2`).

### 4.3 Actual Yosys `synth_xilinx -family xc7` Synthesis (`XC7Z020-1CLG400C`)
Budget: **`53,200` LUT6 | `106,400` FF | `140` `RAMB36E1` | `220` `DSP48E1`**

| Synthesized Module (`rtl_zybo_v3/`) | LUTs (LCs/`$lut`) | FFs (`FD*`) | `RAMB36E1` equiv | `DSP48E1` |
|---|---:|---:|---:|---:|
| [bitlinear_rolled_a4.sv](file:///home/matt/compression/rtl_zybo_v3/bitlinear_rolled_a4.sv) + [trit5_unpack_lut.sv](file:///home/matt/compression/rtl_zybo_v3/trit5_unpack_lut.sv) (720 `INT4` lanes + balanced tree + 16×3072×72b ROM) | **21,177** | 1,132 | **96.0** (`96 R36`) | **3** |
| [bigram_emb_unit.sv](file:///home/matt/compression/rtl_zybo_v3/bigram_emb_unit.sv) (`INT6` emb + `INT4` BigramEmb) | **888** | 128 | **20.0** (`20 R36`) | **4** |
| [conv_mingru_stage1.sv](file:///home/matt/compression/rtl_zybo_v3/conv_mingru_stage1.sv) (Conv `k={4,8,16}` + MinGRU + 3 PWL LUTs) | **1,697** | 189 | **5.0** (`1 R36 + 8 R18`) | **7** |
| [rmsnorm_pwl_unit.sv](file:///home/matt/compression/rtl_zybo_v3/rmsnorm_pwl_unit.sv) (Shared RMSNorm/SubLN + `rsqrt` LUT) | **1,749** | 178 | **0.0** | **12** |
| [hash_sram_1r1w.sv](file:///home/matt/compression/rtl_zybo_v3/hash_sram_1r1w.sv) (`B=1`, 2L×8H×512×16b Tied Hash) | **13,009** *(~250*)* | 8,481 *(~280*)* | **4.0** (`8 R18`) | **0** |
| [copy4h_lru2_sram.sv](file:///home/matt/compression/rtl_zybo_v3/copy4h_lru2_sram.sv) (`B=1`, 4H×512×2W LRU Copy4H) | **6,770** *(~1,800*)* | 4,548 *(~450*)* | **4.0** (`4 R36`) | **0** |
| [binary_ac_codec.sv](file:///home/matt/compression/rtl_zybo_v3/binary_ac_codec.sv) (Zero-Divider 23b/14b Binary AC) | **154** | 104 | **0.0** | **1** |
| [hashformer_v3_zybo_top.sv](file:///home/matt/compression/rtl_zybo_v3/hashformer_v3_zybo_top.sv) Top FSM + Scalar ROMs (`gamma`/`rmsnorm`/`exp`) | ~1,800 *(est.)* | ~1,200 *(est.)* | **3.5** | ~2 |
| **TOTAL (`B=1`, 1-cycle FF valid masks as-coded)** | **~47,244 (88.8%)** | **~15,960 (15.0%)** | **132.5 / 140 (94.6%)** | **~29 / 220 (13.2%)** |
| **TOTAL (`B=1`, *512-cyc BRAM-parity valid clear)** | **~29,515 (55.5%)** | **~3,660 (3.4%)** | **132.5 / 140 (94.6%)** | **~29 / 220 (13.2%)** |

*\*Note:* Moving `hash_sram_1r1w` and `copy4h_lru2_sram` valid flags into the unused parity bits of their existing `RAMB18E1`/`RAMB36E1` tiles (cleared in 512 cycles at `blk_reset` = `0.125` cyc/byte) saves **~17.7K LUTs (`33%` of Zybo!)** and **~12.3K FFs** at `0` extra BRAMs.

---

## 5. Resource Isolation Rules
- **DO NOT touch `windows-wsl` RTX 3080 Ti** (currently training `2.1M_Zybo_V3_A4`!).
- **DO NOT touch local GB10 GPU** without checking `nvidia-smi` / asking Matt.
- Stay polite on CPU threads (`OMP_NUM_THREADS=4`).
- Keep updates concise & scannable with clickable `file://` links.
