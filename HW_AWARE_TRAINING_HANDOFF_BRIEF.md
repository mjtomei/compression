# Handoff Brief — Practical Hardware-Aware & Fault-Tolerant Training Flow (`HashFormerV2` Epoch 3)

> **Session Mission:** Build, ablate, and finalize a clean, practical **Epoch 3 Hardware-Aware & Fault-Tolerant Training Flow** on `HashFormerV2` (`6.7M_2L_SubLN`, `23M_SubLN`, `2.1M_Zybo_SubLN`) that combines:
> 1. **`A5` (`INT5`) internal switching / bit-flip reduction** (cutting dynamic CMOS toggle energy),
> 2. **Static chip variance & manufacturing defect tolerance** (macro gain/offset mismatch + stuck-at ternary weight faults), and
> 3. **Dynamic near-threshold (`0.45 V`) & radiation SEU bit-flip resilience** (`A5` activations, `MinGRU` state, and `16`-bit Hash SRAM values).
>
> **CRITICAL BOUNDARY:** Do **NOT** export or apply this hardware-aware training flow to the `0.6B` unrollable-attention track (`UNROLLED_06B_HANDOFF_BRIEF.md`) or other tracks until the flow is finalized and verified here first!

---

## 1. Starting Champions & Verified Hardware Context

### Available Trained Checkpoints & Code (`/home/matt/compression`)
- **Primary Champion (`6.7M_2L_SubLN`):**
  - **Code:** `train_v2_canonical.py` (`PRESETS["6.7M_2L_SubLN"]`: `d=528, 2L, 16H, d_ff=1280, key_bits=9, val_bits=16, parallel_sub=True, subln=True, act_bits=5`)
  - **Checkpoint:** `results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt` (`1.25 MB` ROM, `32 KB` SRAM, `2` serial pipeline stages, `35.8%` zeros)
  - **Clean Exact `O(1)` 1-Slot 4 KB AC Baseline (`results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1_results.json`):**
    - **Silesia-12:** **`3.4078 bpb`** (`zstd_spec 3.4259`, `-0.018`)
    - **Modern-7:** **`2.8110 bpb`** (`zstd_spec 3.8184`, **`-1.007` = `1.36×` smaller!**)
    - **Orig-10:** **`2.8080 bpb`** (`zstd_spec 3.5513`, **`-0.743` = `1.26×` smaller!**)
- **Other Baselines Already Trained:**
  - `23M` (`8L` serial, no SubLN): `results/HashFormerV2_23M_A5_Universal_Ep2_Clean_results.json` (`3.3822 / 2.9296 / 2.8755 bpb`, `4.31 MB` ROM, `96 KB` SRAM).
  - `2.1M_Zybo` (`2L` parallel, no SubLN, 100% on-chip Zybo Z7-20 BRAM): `results/HashFormerV2_2.1M_Zybo_A5_Universal_Hard1.pt` (`3.8274 / 3.1826 / 3.1696 bpb`, `0.38 MB` ROM, `16 KB` SRAM).

### Hardware Physics Verified by Our ASIC P&R & SPICE Track (`MACRO_HANDOFF_BRIEF.md`)
Use these real `OpenROAD` + `ngspice 42` numbers to calibrate noise & energy models:
- **`M4` StrongARM Analog Macro (`ngspice 42`):** Valid widths `k ∈ {2, 3, 4, 6, 8}` pass `±15 mV` comparator offset on both `ASAP7` (`0.7 V`) and `SKY130HD` (`1.8 V`). `ASAP7` multi-scale `D2_MS_CoreM4K4_BlkM4K8` hits **`1.76 fJ/MAC`** (`0.48` macro + `0.14` wire + `1.14` glue — `209×` below `INT8` MAC).
- **Direct `A5` Zero-Gating > Delta Differencing:** Real gate-level unit-delay VCD proved direct `A5` zero-gating (`val == 0`) beats delta differencing (`x[t] - x[t-1]`) by **`1.5–1.9×`** on sparse layers (`b3_rec_k`, `b3_w3`). So maximizing **exact `A5 == 0` spatial sparsity** AND **minimizing consecutive `A5` Gray/TC5 transitions** both directly cut silicon switching power!
- **Prior `A5` Flip Sweep (`results/a5_nonosc_internal_sweep_23M_results.json`):** Mild internal `A5` flip regularization (`lam_flip = 0.05`) actually *improved* accuracy (`2.7571 → 2.7436`) while cutting Gray-coded internal flips (`0.718 → 0.708`).
- **Key Architectural Invariants (Lessons Learned — Do NOT Break!):**
  - Always use **`SubLN` (`subln=True`)** on all `W1.58 × A5` models (prevents `SwiGLU` `A5` outlier collapse; gave `-0.061 bpb` on `2.1M_Zybo` and let `6.7M_2L_SubLN` beat `23M`!).
  - **New Next-Gen Base Architecture (`1L_RecThenPar_SubLN`):** `Stage 1: Single Conv+MinGRU (d=744) → Stage 2: HashAttn || FFN in parallel` — same exact `5`-hop (`2`-stage) latency as `2L_wide_parallel`, ~`30%` less recurrent state, `+60%` active buckets (`360.4/512`), and **`-0.045 bpb` better** (`2.449` vs `2.494`)! Also `L=512` beat `L=1024` across all 4 block sizes (`4KB/1KB/512B/256B`) at `1.47×` speedup, and `S=512, vb=32` (`64 KB`) beat `S=1024, vb=16` by `-0.020 bpb`.
  - **Retraining Gate:** Finish the Epoch 3 flow cleanly on `6.7M_2L_SubLN` first; full-corpus retraining of `1L_RecThenPar_SubLN`, `2.1M_Zybo_1L_RecPar_SubLN`, and `23M` is gated on finalizing attention + `L`/`S`/block-size targeting (after which we'll run your finalized Epoch 3 flow on them!).
  - Always use **`HardFromStep1` (`hs=1`)** + **`bal_w = 0.10`** + smooth STE `tau = 0.80 → 0.25` (or `0.25 → 0.10` for Epoch 3 fine-tuning with `lr = 1e-4 .. 3e-4`).
  - **NEVER** apply flip/noise penalties that collapse `q_proj` or `k_untied_proj` hash keys — keep hash keys & hash output `ao` excluded from flip smoothing and monitor `buckets/512` on every checkpoint!

---

## 2. System-Level Fault Model (Compression vs. LLM / Speculator Chips)

Distinguish clearly between our two silicon targets when designing and evaluating fault resilience:

1. **Tier-1 Unrolled Local / Speculator LLM Chips (Near-Threshold `0.45 V`, Radiation-Hardened):**
   - **Static faults** (process variation, per-macro gain/offset mismatch, stuck-at-trit hardwired defects) AND **dynamic transient SEUs** (`A5` activation bit-flips, MinGRU state upsets, `16`-bit Hash SRAM upsets) are **directly tolerated in the forward pass** with zero retry!
   - Goal: Graceful degradation (minimal perplexity / bpb rise) up to `±10–15%` static gain mismatch, `0.5–1.0%` stuck-at-trit defects, and `BER = 10^-3 .. 10^-2` transient bit-flips.
2. **Lossless 4 KB Neural Compressor (`HashFormerV2` + Binary Arithmetic Coding):**
   - **Static chip variance / stuck-at defects:** Encoder and decoder chips can either be identical mask-level designs (or static-calibrated), and fault-aware training keeps compression ratio intact across process corners (`±10%` macro gain mismatch, `0.5%` stuck-at trits) without hurting yield!
   - **Dynamic SEUs:** Lossless AC requires bit-exact encoder/decoder agreement; therefore the tiny **AC codec + 32-bit block CRC** stays at nominal $V_{DD}$ (triggering a rare 4 KB block re-encode/retry on mismatch), while fault-aware training ensures that if SEUs occur in approximate/lossy modes or during low-$V_{DD}$ operation, probability estimates degrade gracefully rather than blowing up entropy.

---

## 3. Concrete Epoch 3 Hardware-Aware Training Recipe to Design & Ablate

Branch directly from **`results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt`** (`lr = 2e-4 → 4e-5` cosine, `0.25–0.50 GB` = `8,192–16,384` steps @ `L=1024`, exact `hs=1`, `bal_w = 0.10`).

### Component 1 — `A5` Activity & Bit-Flip Minimization (`a5_bitflip_sweep.py` + Zero-Gating)
- Apply `smooth_abits_flip_loss` + mild **L1 / exact-zero sparsity push** on `h_rec`, `act` (post-SubLN), `ff_out`, and residual `x` (explicitly **excluding** `q_proj`, `k_untied_proj`, and `ao` so hash buckets stay at `210–245/512`!).
- Sweep `lam_flip ∈ {0.0, 0.05, 0.15, 0.30}` and measure:
  - Exact 1-Slot 4 KB AC `bpb` (Silesia-12 / Modern-7 / Orig-10),
  - Weighted internal `A5` **TC5** and **Gray5** bit-flips/channel,
  - Exact **`val == 0` spatial sparsity %** (which directly drives zero-gated energy in OpenROAD VCD!).

### Component 2 — Static Variance & Defect-Aware Training
Inject differentiable (STE) static perturbations per training step (resampled per batch/step so the model learns a flat, defect-tolerant basin):
1. **Per-Row / Per-Macro Multiplicative Gain Mismatch:** Multiply each `BitLinearA` output row (or `k=8` macro group) by $g \sim \mathcal{N}(1.0, \sigma_g^2)$ with $\sigma_g \in \{0.05, 0.10, 0.15\}$ (clipped to $[0.7, 1.3]$).
2. **Comparator / Analog Offset Noise:** Add small per-macro additive offset calibrated to `M4` StrongARM `±15 mV` margin corners.
3. **Stuck-At Ternary Weight Faults (`p_stuck ∈ {0.001, 0.005, 0.01}`):** Randomly replace a fraction `p_stuck` of quantized ternary weights $w_q \in \{-1, 0, +1\}$ with random stuck values in $\{-1, 0, +1\}$ in the forward pass (STE passes gradients cleanly to underlying weights).

### Component 3 — Dynamic Near-Threshold (`0.45 V`) & Radiation SEU Bit-Flip Training
Inject exact **integer bit-level flips** in the forward pass (with STE backward) during training:
1. **`A5` (`INT5`, 5-bit two's-complement & Gray-coded) Activation Bit-Flips:** Convert quantized `INT5` integers $q \in [-15, +15]$ to 5-bit binary (or Gray code — compare **TC5 vs. Gray5 SEU sensitivity**, since Gray coding also prevents catastrophic MSB sign/magnitude flips!), XOR each bit with `Bernoulli(p_ber)` at `p_ber ∈ {5e-4, 2e-3, 5e-3}` (curriculum ramp from `0 → target`), and map back via STE!
2. **`16`-Bit Binary Hash SRAM Value Upsets:** Randomly flip bits of retrieved `v ∈ {-1, +1}^{16}` in `Dense1SlotHashAttn` at `p_sram_ber ∈ {1e-3, 5e-3, 1e-2}` (note: sign-flipping `1` of `16` value bits is naturally super resilient — verify!).
3. **`MinGRU` Recurrent State Perturbations:** Light transient noise / bit-flips on `h_rec` so errors decay exponentially rather than accumulating over 4 KB blocks.

### Component 4 — Clean Practical Model Upgrades (Parallel / Follow-On)
Once the Epoch 3 flow is dialed in on `6.7M_2L_SubLN`:
1. **Train `23M_SubLN`** (`PRESETS["23M"]` with `subln=True`, `HardFromStep1 + L=1024`, `1.5–2.0 GB` on 3080 Ti) — check how much `SubLN` pushes `23M` past `3.382 / 2.930 / 2.876`!
2. **Train `2.1M_Zybo_SubLN`** (`0.5–1.0 GB`, `HardFromStep1 + L=1024`, `subln=True`) — quantify the `SubLN` gain on our 100%-BRAM Zybo Z7-20 FPGA model (`121/140` BRAM36; coordinate with `FPGA_HANDOFF_BRIEF.md` / `zybo_fpga_golden.py` before modifying `PRESETS["2.1M_Zybo"]`).

---

## 4. Required Benchmark & Verification Suite (What "Done" Looks Like)

Produce a single clean benchmark script (e.g., `eval_hw_fault_robustness.py`) and saved JSON (`results/hw_aware_ep3_fault_sweep.json`) comparing **Clean `6.7M_2L_SubLN`** vs. **Epoch 3 HW-Aware `6.7M_2L_SubLN`** across:

| Stress Axis | Sweep Points (Exact 1-Slot 4 KB AC) | Target Outcome |
|---|---|---|
| **Clean Baseline (`0` faults)** | Full 29-file 16-blk (Silesia-12, Modern-7, Orig-10) | `< +0.02–0.03 bpb` overhead vs. clean `3.408 / 2.811 / 2.808` |
| **Static Gain Mismatch (`σ_g`)** | `0%, 5%, 10%, 15%, 20%` (multi-seed mean ± std) | Dramatically flatter curve at `10–20%` mismatch |
| **Static Stuck-At Trit Faults** | `0%, 0.1%, 0.5%, 1.0%, 2.0%, 5.0%` | Minimal degradation up to `1–2%` stuck trits |
| **Dynamic `A5` SEU Bit-Flips (TC5 vs. Gray5)** | `BER = 0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2` | Prove Gray5 + SEU-aware training survives `BER = 10^-3..10^-2` cleanly |
| **Dynamic `16`-bit Hash SRAM Upsets** | `BER = 0, 1e-3, 5e-3, 1e-2, 5e-2` | Confirm Hash SRAM tolerates extreme SEU rates (`> 1%`) |
| **Switching Energy Proxies** | Layer-wise `TC5` flips, `Gray5` flips, `val == 0` sparsity % | Measurable toggle drop + higher `val == 0` sparsity for OpenROAD VCD |

---

## 5. Workspace, Git, and Compute Rules
- **Workspace:** `/home/matt/compression` (public GitHub repo `mjtomei/compression`, on `main`).
- **Git Safety:** Never switch branches in `/home/matt/compression` (other active sessions share this directory). Commit new scripts and JSON results cleanly on `main`.
- **Public-Repo Hygiene:** Never commit `.pt` checkpoints, `.log`, `.npz`, `.v`, local IPs, Colab CU balances, or personal paths.
- **Compute Coordination:** Check `nvidia-smi` locally (NVIDIA GB10) and remotely (RTX 3080 Ti) before starting GPU runs so you never collide with the Weight-Structure session (`WEIGHT_STRUCTURE_HANDOFF_BRIEF.md`). If using Colab CLI (`.colab_venv/bin/colab --auth=adc`), use a unique session name (e.g., `hf_hwep3_*`) with `trap cleanup EXIT`.
- **Handoff Gate:** Once the Epoch 3 Hardware-Aware + Fault-Tolerant flow is finalized and passes the full fault-sweep table above, present the recipe to Matt for sign-off before passing it to the `0.6B` unrollable-attention session (`UNROLLED_06B_HANDOFF_BRIEF.md`).
