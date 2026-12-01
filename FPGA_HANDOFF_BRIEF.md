# Handoff Brief: Zybo Z7-20 (`XC7Z020`) 100%-On-Chip-BRAM FPGA Implementation of `HashFormerV2` (`2.1M_Zybo`)

## 1. Mission & Target Hardware
Build, simulate (Verilator bit-exact), synthesize (Vivado `xc7z020clg400-1`), and deploy a **100%-on-chip-BRAM, zero-DDR3, zero-multiplier `HashFormerV2` lossless 4 KB block compressor/decompressor** on Matt's **Digilent Zybo Z7-20 (`XC7Z020-1CLG400C`)**!

### Target FPGA Budget (`xc7z020clg400-1`)
- **LUT6s:** `53,200`
- **Flip-Flops:** `106,400`
- **Block RAM (`RAMB36E1`):** **`140` tiles (`630 KB` = `5,160,960` bits)** — each `RAMB36E1` splits cleanly into two independent `RAMB18E1` (`18 Kb`) banks!
- **DSP48E1:** `220` (available for tiny scalar scales / RMSNorm / MinGRU / AC — **0 DSPs needed for ternary matmuls!**)
- **Target Clock:** `100–150 MHz`

---

## 2. Canonical Zybo Model Spec: `PRESETS["2.1M_Zybo"]`
Already registered in `/home/matt/compression/train_v2_canonical.py`:
```python
"2.1M_Zybo": dict(
    d_model=288,      # Divisible by 3 (3-scale conv), 8, 16, 32!
    n_layers=2,       # Shallow 2-layer wide parallel (only 2 serial backbone stages!)
    n_heads=8,        # 8 heads/layer -> 16 heads total -> 16 KB Hash SRAM!
    d_ff=720,         # SwiGLU hidden dim (2.5x d_model)
    key_bits=9,       # 512 buckets per head
    val_bits=16,      # 16-bit binary {-1,+1} value vector per bucket
    act_bits=5,       # A5 (INT5, symmetric [-15, +15])
    parallel_sub=True # MinGRU || HashSRAM || SwiGLU FFN in parallel from 1 RMSNorm!
)
```

### Exact Parameter & On-Chip BRAM36 Budget (100% On-Chip, ZERO DDR3!)
| Component | Shape / Count | Packing | Size | `RAMB36E1` Tiles |
|---|---|---|---:|---:|
| **Layer 0 & 1 Ternary Weights (`BitLinearA`)** | `2 × 975,744 = 1,951,488` trits | 5 trits/byte (base-3 ROM/LUT unpack) | `381.1 KB` | `85` |
| **Output `head` (`256 × 288`)** | `73,728` trits | 5 trits/byte | `14.4 KB` | `3` |
| **Inline Hash SRAM (`2L × 8H × 512 × 17b`)** | `16` independent `512 × 17b` `1R1W` banks | `1` `RAMB18E1` per head! | `17.0 KB` | `8` |
| **Byte Embedding (`257 × 288`)** | `74,016` values | `INT8` | `72.3 KB` | `16` |
| **Conv Shift Buffers + MinGRU State + Scales/Norms** | `2 × (4+8+16)` taps + `γ`/RMSNorm `INT16` | `INT8/INT16` | `~18 KB` | `4` |
| **TOTAL USED** | **`2.10M` total (`2.03M` ternary)** | **100% On-Chip** | **`~503 KB`** | **`116 / 140` (`82.9%`)** |
| **Spare BRAM36 Headroom** | AXI-Stream FIFOs, 4 KB block buffer, AC tables | — | `127 KB` | **`24` tiles free!** |

*(Alternative zero-unpack option: if you want raw `2`-bit/trit with zero base-3 LUT decoding, trim to `d=264, d_ff=640` → `1.66M` trits = `91` BRAM36 tiles → `117 / 140` BRAM36 total. Keeping `2.1M_Zybo` with a tiny `256 × 10b` LUT unpacker gives `+22%` more parameters for ~100 LUT6s!)*

---

## 3. Exact Mathematical & RTL Pipeline Spec (Reference: `train_v2_canonical.py`)
Every single operation is defined in `/home/matt/compression/train_v2_canonical.py` (and bit-exact binary AC in `/home/matt/compression/arith_coder.c`):

### A. Input & Byte-Exact `4 KB` Block Protocol
- Independent `4,096`-byte blocks (`t = 0..4095`).
- Input at step `t`: `x_in[0] = 256` (BOS token), `x_in[t] = raw_byte[t - 1]` for `t >= 1`.
- Reset all `16` Hash SRAM valid bits (`512`-bit register per head = 1-cycle reset!) and MinGRU/Conv state to `0` at `t = 0`.
- On-disk block format: `[4-byte header (uncompressed len / raw-bailout bit)] + [32-bit Binary AC payload]`.

### B. `BitLinearA` (`W1.58 × A5` Zero-Multiplier Matrix-Vector Multiply)
1. **Per-token symmetric `A5` (`INT5`, `[-15, +15]`) activation quantization:**
   - `amax = max_j |x_j|`, `scale = amax / 15`
   - `xq_j = clamp(round(x_j / scale), -15, +15)` (`5`-bit signed integer!)
2. **Ternary dot product (ZERO multipliers!):**
   - `acc_i = sum_j (w_q[i, j] * xq_j)` where `w_q ∈ {-1, 0, +1}` → pure add/sub/skip!
3. **Row rescaling (1 scalar multiply per output row, NOT per weight!):**
   - `y_i = acc_i * (gamma_i * scale) + bias_i` (using `Q1.15` fixed-point `gamma_i` + `1` DSP48 per lane!).

### C. Parallel `HashFormerV2Block` (`parallel_sub=True`, 2 Layers)
From ONE shared `RMSNorm(x)` (`xn`), all three branches execute **in parallel** and sum back into the residual `x = x + rec_o + ao + ff_o`:
1. **Branch 1 — `MultiScaleCausalConv` + `MinGRU`:**
   - Split `xn` (288 channels) into three `96`-channel groups: depthwise causal Conv1D with kernel sizes `k = 4, 8, 16`, followed by `SiLU` (tiny `INT8` LUT).
   - `k_raw = rec_k(hc)` (with learned per-channel horizon bias), `v_raw = rec_v(hc)`.
   - **Exact 1-cycle scalar recurrence (per channel `c = 0..287`):**
     - `z = sigmoid(k_raw)` (`1 - a`), `v_pos = softplus(v_raw) + 1e-4` (both tiny piecewise-linear / LUTs!)
     - `h[t] = (1 - z) * h[t-1] + z * v_pos`
   - `rec_o = rec_out(h[t])`.
2. **Branch 2 — Dense `1-Slot 1R1W` Inline Binary-Key Hash SRAM (`8` heads, `1` cycle!):**
   - `q_raw = q_proj(xn)` (`8 × 9 = 72` bits); `k_untied = k_untied_proj(xn)` (`4 × 9 = 36` bits).
   - First `4` heads tie `k = q`; last `4` heads use `k_untied`.
   - `q_addr[h]` = 9-bit integer from `(q_raw[h] > 0)`; `k_addr[h]` = 9-bit integer from `(k_raw[h] > 0)`.
   - `v_bits[h]` = 16-bit binary vector from `(v_proj(xn)[h] > 0)` (maps `0 → -1, 1 → +1`).
   - **Exact SRAM timing (`t >= 1`; at `t == 0` read returns `0`):**
     1. **Write** `SRAM[h][k_addr_prev[h]] ← {valid=1, v_bits[h]}` (key from `t - 1`, value `v_bits` from current `t` — matches `train_v2_canonical.py` `table[ka[t-1]] = t`!)
     2. **Read** `{vld, val} ← SRAM[h][q_addr[h]]` (with write-before-read forwarding if `q_addr[h] == k_addr_prev[h]`!)
     3. Multiply `val` by learned per-head scalar `v_scale[h]` (or `0` if `!vld`) → `out_proj` (`128 → 288`).
3. **Branch 3 — SwiGLU FFN (`288 → 2×720 → 288`):**
   - `[u, g] = w12(xn)`; `act = SiLU(u) * g`; `ff_o = w3(SubLN(act))`.

### E. Architectural Upgrade (New Base Target — Keep RTL Parameterized!)
- **`SubLN` (`RMSNorm` right before `w3` and `rec_out`, `< 3 KB` scalars, `0` extra pipeline stages):** Mandatory for `W1.58 × A5` stability; gave **`-0.061 bpb`** on `2.1M_Zybo` at `4 KB` (`2.713` vs `2.773`) and **`-0.077 bpb`** at `256 B`!
- **`1L_RecThenPar_SubLN` (New Base Architecture):** `Stage 1: Single Conv+MinGRU → Stage 2: HashAttn || FFN in parallel`. Identical `2`-stage / `5`-hop critical path to `2L_wide_parallel`, ~`30%` less Conv+MinGRU state BRAM, half the recurrent modules, `+60%` active hash buckets, and **`-0.045 bpb` better** on `6.7M` (`2.449` vs `2.494`). Maps cleanly to **`2.1M_Zybo_1L_RecPar_SubLN`** (`d=408, 1L, 16H, d_ff=912`, `~0.39 MB` ROM, `16 KB` SRAM)!
- **Intra-4 KB Parallelism:** Splitting a 4 KB block into **`2 × 2048 B`** parallel sub-blocks costs only **`+0.022 bpb`** across 29 files and already saturates a 2-stage pipeline on a single 4 KB block!
- **Retraining Gate:** Full-corpus retraining of the final `2.1M_Zybo_1L_RecPar_SubLN` weights is gated on finalizing attention + `L`/`S`/block-size targeting — keep RTL modular/parameterized for `1L_RecThenPar + SubLN`.

### D. Output Head + Bit-Tree Binary Arithmetic Coder
- `logits = head(RMSNorm(x))` (`256` logits).
- Softmax (`256`-way, fixed-point `exp` LUT) → exact 8-level binary prefix tree (`byte_probs_to_bit_probs` in `dwn_byte_lut6.py`) → 32-bit state / 28-bit frequency Witten–Neal–Cleary Binary Arithmetic Coder (`arith_coder.c`, `TOTAL_FREQ = 1 << 28`).
- *Hardware optimization note:* A `16`-bit or `14`-bit frequency AC (`TOTAL_FREQ = 1 << 14`) uses tiny integer dividers/multipliers (1 DSP48!) with `< 0.002 bpb` overhead vs `28`-bit — verify exact round-trip encode→decode bit-identity in simulation!

---

## 4. Recommended Rolled FPGA Architecture on Zybo Z7-20
- **Rolled Ternary Dot-Product Engine:**
  - Read `80–120` ternary weights/cycle across `~16–24` parallel BRAM36 banks (`5` trits/byte → `~320–480` ternary weights/cycle = **`~320–480` `INT5` add/sub lanes**, taking only **`~8K–14K` LUT6s = `15–26%` of Zybo!**).
  - At `150 MHz` with `384` ternary add/sub lanes:
    - `2.03M` weights ÷ `384` lanes ≈ **`~5,300` cycles/byte** (`~28 KB/s` single-stream).
    - **Batching `16–32` independent 4 KB blocks in spare BRAM** (reusing each BRAM weight read across `16` blocks with `16` parallel `INT5` accumulators per lane!): hits **`~0.4–0.9 MB/s`** on a `$200` Zybo Z7-20 with **ZERO DDR3!**
  - *(And if you want to explore a **LUT-6 `B=4` precompute / CSE** folded array, `288/4 = 72` slices per row cuts active adds another `~2.5×`!)*

---

## 5. Immediate Milestones for This FPGA Session
1. **Fixed-Point Golden Simulator (Python/C++):** Quantize activations (`A5`), RMSNorm, MinGRU (`sigmoid`/`softplus` LUTs), `SiLU` LUT, Softmax LUT, and `16`-bit Binary AC — verify `< 0.01 bpb` drift vs PyTorch FP32/BF16 and **100% lossless byte-exact encode→decode round-trip**!
2. **Export Real Weights & Golden Vectors:** Once a `2.1M_Zybo` checkpoint is trained (pane `0.0` can train one on the 3080 Ti in ~1 hr after the current run, OR you can test immediately with random/dummy weights or a quick 5-min Colab specialist `2.1M_Zybo`!).
3. **Synthesizable SystemVerilog / Verilog RTL + Verilator Cosim:**
   - `bitlinear_rolled_a5.sv` (5-trit unpacker + `INT5` add/sub tree + row rescaler)
   - `hash_sram_1r1w.sv` (`8 × RAMB18E1` parallel banks + 1-cycle reset valid bitmask + bypass)
   - `mingru_conv_unit.sv` & `binary_ac_codec.sv`
   - Top-level `hashformer_zybo_top.sv` with AXI-Stream / AXI-Lite PS interface.
4. **Vivado Synthesis & Implementation (`xc7z020clg400-1`):** Verify exact LUT6 %, FF %, BRAM36 % (`<= 140`), DSP %, and `Fmax` (`>= 100–150 MHz`) — plus check if Vivado is installed locally or on `windows-wsl`!

---

## 6. Resource Isolation Rules (IMPORTANT!)
- **DO NOT touch `windows-wsl` RTX 3080 Ti:** Pane `compression:0.0` is running Universal `23M` Ep2 + `6.7M_2L` parallel training on it.
- **DO NOT touch local GB10 GPU** without checking `nvidia-smi` / asking Matt.
- **Window 1 (`compression:1.0`):** Running CPU-only ASIC OpenROAD/ngspice macros (stay polite with thread counts if running heavy Vivado/Verilator builds on local CPU).
- **Pane `compression:0.1` (`hashformer-qwen`):** Using Colab CLI (`hf_attn_*`) for attention scaling research.
- **Communication style:** Matt reads on smart glasses — keep updates concise, scannable, and well-formatted with clickable `file://` links.
