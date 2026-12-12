# Attention Macro Handoff Brief (Status: Parked Reference — Ready When LLM Hardware Module Starts)

**From:** Pane `0.1` (`hashformer-qwen`) → Pane `1.0` (ASIC / OpenROAD / SPICE)  
**Supersedes:** Dec 3 `15M` `ZeroMult-GDN + TCAM_256 + CopyBoost` draft (retired after 21-arm `30M`, 5-arm `150M`, and flagship `0.6B` `4K → 131K` validation).  
**Full Empirical Report:** [`WAFER_ATTENTION_06B_REPORT.md`](file:///home/matt/compression/WAFER_ATTENTION_06B_REPORT.md)  
**Canonical Reference Code:** [`exp_600m_f3_scaleup.py`](file:///home/matt/compression/exp_600m_f3_scaleup.py)

---

## 1. Validated Wafer-Scale Attention Champion (`30M → 150M → 0.6B`, `4K → 131K`)

### Architecture: `Mamba2_YOCO_MultiStage_PartRoPE25` on Unified `F3` Silicon
- **Unified `F3` Dense Backbone (`100%` of all 24-layer dense matmuls):** `W1.58` Ternary (`{-1, 0, +1}`) × `A4` (`INT4 [-7, +7]`) + `ReLU²` + `SubLN`.
  - Measured at `0.6B` (`567.3M` main): **`34.2%` ternary weight zeros**, **`98.0%` exact FFN `A4 == 0` zeros**.
  - All FFN (`up`, `down`), Mamba-2 (`in_proj`, `out_proj`), and global attention (`q_proj`, `q_prefetch_proj`, `k_proj`, `v_proj`, `o_proj`) projections use the exact existing **Track A / Track B / Unified `E`-Weight Bit-Serial `A4` ternary macros**.
- **`3:1` Hybrid Cadence (`18×` Mamba-2 SSD + `6×` Global Attention sharing `3` `INT4` KV Banks at `0.6B`; generalizes to `4` shared banks on an 80L `70B` wafer):**
  - **75% of layers (`18 / 24`):** `O(1)`-state smooth **Mamba-2 SSD** (`expand=2`, `headdim=64`, `d_state=64`, `conv1d k=4`). Inner recurrence is `<0.5%` of total FLOPs and must stay smooth (`INT8/FP8/BF16`; quantizing `B/C` to ternary + `po2` lost `+6.06` PPL and `-80 pts` Needle at `30M`).
  - **25% of layers (`6 / 24`, layers `3, 7, 11, 15, 19, 23`):** Global full-width `INT4` KV attention (`20H × 64d`) sharing **3 Multi-Stage YOCO KV banks** (`L3 → L3,L7`; `L11 → L11,L15`; `L19 → L19,L23`) with **`25%` Partial-RoPE (`base=5M`, `rope_dim=16`) + `75%` NoPE + `SSMax`** (`log` temperature scaling).
- **Zero-Stall Hardware Co-Design Modes (Verified End-to-End at `4K → 131K`):**
  - **Zero-Stall Decode (`bubble_prefetch`):** Decoupled `q_prefetch_proj` (`W1.58 × A4`) predicts next-token query during the previous token's bubble to prefetch `Top-64` KV entries alongside a `W=32` local window (`≤ 96` L0 slots total).
  - **Zero-Stall Prefill (`chunk64_prefill`):** 64 prompt tokens share a single KV scan (`64×` fewer Stage-1 reads).
  - **Zero DRAM Page-Thrash (`chrono_pagebound`):** Chronologically page-bounded KV fetch.

---

## 2. Verified `0.6B` Flagship Results (`1.0B` Tok, `4K → 131K`) vs. `100%` `BF16` Baselines

Result JSONs: [`exp_600m_mamba2_yoco3bank.json`](file:///home/matt/compression/results/exp_600m_mamba2_yoco3bank.json) · [`exp_600m_full_bf16.json`](file:///home/matt/compression/results/exp_600m_full_bf16.json) · [`exp_150m_full_bf16_gb10.json`](file:///home/matt/compression/results/exp_150m_full_bf16_gb10.json)

| Metric | **`150M` `Full_BF16`** *(100% BF16, `500M` tok)* | **`0.6B` `Full_BF16`** *(100% BF16, `1.0B` tok)* | **`0.6B` `Mamba2_YOCO_3Bank`** *(`F3 W1.58×A4`, `1.0B` tok)* |
| :--- | :---: | :---: | :---: |
| **Main Params / Body Wt Bytes** | `152.6M / 255 MB` (`305 MB` total) | `553.2M / 1,022 MB` (`1,106 MB` total) | `567.3M /` **`104 MB`** (**`188 MB` total** — `1.6×` < `150M` BF16!) |
| **FFN `A4` Zeros / KV per Tok** | `0.0% / 49.2 KB` (`6.44 GB @ 131K`) | `0.0% / 122.9 KB` (`16.1 GB @ 131K`) | **`98.0%` / `3.84 KB`** (**`0.50 GB @ 131K`** — `12.8×` < `150M`, `32×` < `0.6B`!) |
| **`L=4K` FW / Code PPL** | `31.65 / 3.12` | **`21.92 / 2.29`** | **`25.51 / 2.34`** *(`chunk64_prefill`; `+3.59` FW / `+0.05` Code vs `0.6B` BF16)* |
| **`L=16K` FW / Code PPL** | `31.27 / 2.71` | **`21.66 / 2.05`** | `25.64 /` **`2.16`** *(`chunk64` FW / `bubble_prefetch` Code)* |
| **`L=131K` FW (Tail) / Code PPL** | `45.75 (65.4) / 5.58` | **`28.48`** `(36.2)` / **`3.44`** | **`31.67 (33.8)`** `/ 4.01` *(`chunk64_prefill` — beats `0.6B` BF16 tail!)* |
| **Paraphrased Needle `64K / 131K`** | `50.0% / 0.0%` | `30.0% / 0.0%` | **`100.0% / 80.0%`** *(both `dense` and zero-stall `bubble_prefetch`!)* |
| **Code Far-Copy `>512/>2K/>8K` @ `16K`** | `60.6 / 39.3 / 24.7%` | `68.6 / 50.0 / 40.6%` | **`68.6 / 51.0 / 52.4%`** *(`bubble_prefetch`, `+11.8 pts` @ `>8K`!)* |
| **Code Far-Copy `>512/>2K/>8K` @ `131K`** | `32.2 / 21.8 / 17.4%` | `42.3 / 30.9 / 25.2%` | **`47.0 / 32.5 / 27.1%`** *(`chunk64`; `BP`: `45.7 / 31.6 / 26.3%`)* |

- **Iso-parameter short-context (`4K`, uncompensated `1×` geometry):** Lands cleanly between `150M` and `0.6B` `100%` `BF16` (`25.51` vs `31.65` / `21.92` FW; `2.34` vs `3.12` / `2.29` Code), with the quantization gap **shrinking with scale** (`+4.95` at `150M` → `+3.59` at `0.6B`).
- **Iso-memory (`0.6B` `YOCO_3Bank` uses `1.6×` fewer total weight bytes and `12.8×` less KV SRAM than `150M` `BF16`):** Crushes `150M` `BF16` across every tier and every length.
- **Long-context (`64K–131K`):** Beats **both** `150M` and `0.6B` `100%` `BF16` outright on Disjoint Paraphrased Needle (`100% / 80%` vs `30% / 0%`) and Natural Code Far-Copy (`47.0%` vs `42.3%`).

---

## 3. Attention-Specific Silicon Macros to Size (When LLM Hardware Module Starts)

All `>99.5%` GEMM FLOPs already map 1:1 to our verified `F3` bit-serial `A4` ternary macros. The **only new attention-specific macros** needed are:

### Block A — Smooth Mamba-2 SSD Inner Recurrence Unit (75% of Layers, `<0.5%` of Total FLOPs)
- Depthwise `conv1d` (`k=4`, `d_inner + 2*d_state` channels) + `SiLU` + `dt = softplus(dt + dt_bias)` + scalar decay `a_t = exp(dt * A)`.
- Per-head `64 × 64` recurrent state `h_t = a_t * h_{t-1} + dt * (x_t ⊗ B_t)`, readout `y_t = h_t · C_t + D_skip * x_t`, `RMSNorm(y) * SiLU(z)`.
- **Pre-RTL audit recommended:** Verify `INT8` / `FP8` / `BF16` bit-widths for `h_t` and `conv1d` directly on our saved `0.6B` checkpoint (`checkpoints_600m/ckpt_600m_Mamba2_YOCO_3Bank_MultiStage_PartRoPE25.pt`, zero retraining needed).

### Block B — Multi-Stage Shared `INT4` KV Bank SRAM (`3` Banks @ `0.6B`, `4` Banks @ `70B`)
- Full-width `INT4` `K` and `V` (`3.84 KB/tok` at `0.6B`; `~5–8%` of a `300 mm` `3 nm` wafer @ `1M` context for `70B`, `~0.6–1.0%` @ `131K`).
- `25%` Partial-RoPE (`rope_dim=16`, `base=5M`) + `75%` NoPE + per-head `SSMax` scalar temperature.

### Block C — Zero-Stall `BubblePrefetch` L0 Buffer & Tiny Exp LUT (Global Layers Only)
- `L0` active slot buffer: **`W=32` local + `Top-64` prefetched = `96` slots/head** (`INT4` K/V).
- Tiny 16-entry `exp` LUT over only those `≤ 96` active slots (zero-floor `pow2` is viable for PPL, while the tiny 16-entry `exp` LUT over 96 slots preserves `100% @ 64K / 80% @ 131K` Needle at negligible area).
- Prefill path supports `Chunked-64` shared scan (`64×` Stage-1 bandwidth reduction).

---

## 4. What Was Retired (Do Not Synthesize)
- **Zero-Mult `GDN` (`TCAM_256` / `AddTCAM`)** & **Smooth `Qwen3Next` GDN:** Trailed Mamba-2 SSD on PPL, Far-Copy, and training speed (`2.86×–4.4×` slower).
- **Zero-Mult Mamba-2 (ternary `B/C` + `ReLU` + `po2`):** Lost `+6.06` FW PPL and `-80 pts` Needle at `30M`.
- **`DeepSeek MLA`, `Llama-4 iRoPE`, `Titans TTT-MLP`, pure `O(1)` linear-only, `PageBloom`, and `Ternary-K`:** All failed Tier-2 associative recall (`0–35%` Needle) on `F3`.
