# Handoff Brief: `hashformer-qwen` — Unrollable Attention & Scaling Hardware-Native Primitives to `0.6B`-Level Quality

## 1. Overarching Paper & Two-Tier Silicon Vision
We are unifying four hardware-software co-design tracks under the paper theme ***"I.I.D. Assumptions Considered Harmful"***:

1. **Primary Deployed Target (running in pane `compression:0.0`):**
   - **`HashFormerV2`** — zero-multiplier `W1.58` Ternary (`{-1, 0, +1}`) × `A5` (`INT5`, `[-15, +15]`) `O(1)`-per-byte compressor with Dense `1-Slot 1R1W` inline binary-key Hash SRAM (`32–96 KB`), already beating per-domain `zstd -19 -D` across all 8 specialists (`1.24 MB` weights: `2.15×` smaller on `sdrbench_fp`, `2.12×` on `loghub`, `1.40×` on `audio_pcm16`, `1.34×` on `highres_img`, `1.24×` on `prose`/`code`, `1.22×` on `real_bf16_w`, `1.14×` on `elf_x86_64`) and beating `Qwen3-0.6B + 10M LoRA` on binary files (`elf_tar`, `elf_sqlite3`, `raw_image_512`, `raw_bf16_weights`).
2. **Secondary Target (YOUR TRACK — `hashformer-qwen`):**
   - **Scale our unrollable hardware primitives to `0.6B`-level quality (`Qwen3-0.6B` / `Qwen3.5-0.8B` class)** to prove out a **Two-Tier Hard-Coded Silicon Stack** (calibrated later against Window 1's real `OpenROAD` + `ngspice 42` macro numbers):
     - **Tier 1 (Fully Unrolled Hardwired Local / Speculator Chip, `0.6B–30B`):** Zero ROM — static ternary weights baked directly into `INT5` CSE wires & adders, running at near-threshold `~0.45 V` (`2.8×` lower energy/op) + trained weight/activation sparsity + bit-flip minimization → `10M–250M+` tok/s ultra-low-latency local model / draft speculator!
     - **Tier 2 (Frontier Via Mask-ROM Chip, `~300B–500B` MoE, Zero HBM):** `~50 GB` distributed on-chip via-ROM (`~65–260 TB/s`) + rolled `INT5` macros, paired with the Tier-1 unrolled speculator chip.
3. **Window 1 (`compression:1.0`):** Independently synthesizing real `SKY130`/`ASAP7` OpenROAD P&R + `ngspice 42` macros on CPU.

---

## 2. Verified Hardware Primitives Already Established (Baseline to Build On)
All key reference code & verified results live in `/home/matt/compression/`:
- **Core model code:** `/home/matt/compression/train_v2_canonical.py` (`BitLinearA`, `Dense1SlotHashAttn`, `HashFormerV2Block`, `HashFormerV2`, `parallel_mingru_scan`).
- **Locked-in verified primitives:**
  - **`W1.58` Ternary × `A5` (`INT5`, `[-15, +15]`):** Practically lossless vs `A6` (`+0.0029 bpb`), cuts bit-flips `-57%` (`2.01 → 0.87`), `65%` exact activation zeros (`eq0`), `37.5%` narrower adder trees & buses (`results/act_precision_ablation_23M_results.json`).
  - **Shallow-Wide Parallel Decode Blocks (`2L_wide_parallel` / `2L_wide_serial`):** Verified in `results/colab_depth_latency_complete_2x2.json` (`~6.7M`, `32 KB` SRAM):
    - `4L_serial` (`12` serial stages): `2.5600 bpb`
    - **`2L_wide_serial`** (`d=528, 2L, 16H`, `6` stages — `2×` shallower!): **`2.5330 bpb`** (`-0.027` BETTER 4-for-4!)
    - **`2L_wide_parallel`** (`MinGRU || HashSRAM || FFN`, ONLY **`2` serial stages — `6×` fewer stages / `~4×` lower decode latency!**): **`2.5850 bpb`** (`+0.025` vs `4L_serial`, beats `4L_parallel` `2.5944`!).
  - **Mandatory `SubLN` (`RMSNorm` before `w3` & `rec_out` / attn out-proj):** Essential for `W1.58 × A5` scaling — without `SubLN`, `SwiGLU` outliers exploded to `>2,300` and destroyed per-token `A5` `absmax` precision. Adding `SubLN` gave `-0.061 bpb` on `2.1M_Zybo` (`-0.077` at `256 B`) and let `6.7M_2L_SubLN` beat our `3.4×` larger `23M` (no-SubLN) model!
  - **New Optimal Base Block — `1L_RecThenPar_SubLN` (`Conv+MinGRU → HashAttn || FFN`):** Identical `2`-stage (`5`-hop) critical path to `2L_wide_parallel`, ~`30%` less recurrent state, `100%` of hash heads get contextual keys (`+60%` active buckets `360.4/512`), and **`-0.045 bpb` better** (`2.449` vs `2.494`) at `22%` faster training!
  - **Context `L` & Iso-SRAM `val_bits` Findings:** `L=512` beat `L=1024` across all 4 test sizes (`4KB/1KB/512B/256B`) at `1.47×` speedup; at equal SRAM (`64 KB` or `16 KB`), wider value width beats deeper `S` (`S=512, vb=32` beat `S=1024, vb=16` by `-0.020 bpb`). Full-corpus retraining of the big compressors is gated on finalizing your attention work + our `L`/`S`/block-size plan.
  - **Hardware BPE (`V = 1,024`, `2–4` byte greedy LUT):** Verified in `results/colab_hwbpe_sweep_results.json` — **`1.90×` bytes/token speedup** (`~2×` faster & `2×` lower energy/byte) on prose/code at `+0.030 bpb` (better on prose `-0.024`).
  - **What we DROPPED for now:** Training-time weight compression (`lam_comp` / STE VQ codebook) — unconstrained `W1.58 × A5` with standard exact CSE is simpler, avoids any quality/key-collapse risk, and already fits easily in Mask-ROM (`~119 MB` for `0.6B`, `~1.98 GB` for `10B`).
  - **Key lesson on sparse write gating (`wg`):** Earlier hard-penalized binary write gates died (`W → 5%`) due to a **one-way softmax ratchet** (`w_pen = -3.0` pushed `wg = 0` below `null_thresh` so `softmax ≈ 3e-8` → zero gradient ever woke `wg` up). If re-testing write gating, avoid dropping `wg = 0` into a zero-gradient dead zone!

---

## 3. Your Core Mission: Solving Unrollable Attention & Scaling to `0.6B`-Level Quality
**Matt's central architectural question:**
> *"The savings from ternary are more obvious, but an attention mechanism that is unrollable and has the same performance is not. We will probably want SRAM banks shared by attention heads somehow, set-associative SRAM, pipelined/multiported sharing, multiple accesses per head, conflict-avoidance loss, and re-testing gating — while also benchmarking tiny-window local XNOR attention and Gated DeltaNet so we know our lower-cost mechanism isn't hurting performance too much."*

### Exact Experimental Roadmap to Tackle First
Start with fast, apples-to-apples head-to-head ablations (e.g., `6.7M–23M` on prose + code + language modeling / in-context retrieval tasks — e.g., FineWeb-Edu, code, and synthetic/real associative recall / needle-in-haystack!), then scale the winner toward `0.6B` (either via scaling law `6.7M → 23M → 60M → 150M+` AND/OR architectural surgery / continual QAT starting from `Qwen3-0.6B-Base` / `Qwen3.5-0.8B-Base`):

1. **Primary Candidate — Shared, Banked, Multi-Read, Set-Associative Hash SRAM (Zero Dynamic Multipliers!):**
   - **Current baseline:** Strictly `1` read + `1` write (`1R1W`) per head into isolated private `512 × 16b` (`1 KB`) direct-mapped banks (`1-Slot`).
   - **Upgrades to test systematically:**
     - **2-Way / 4-Way Set-Associative SRAM:** Each bucket stores `2–4` `(tag, value)` slots and performs `1`-cycle parallel XNOR-popcount tag match across the `2–4` ways (fuzzy `O(1)` nearest-neighbor lookup without scanning `L` tokens!).
     - **Multiple reads per head (`2–4` queries/head):** Let each head emit `R = 2` or `4` complementary hash queries per token instead of just `1`.
     - **Shared multiport / banked SRAM across heads + Conflict-Avoidance Loss:** Pool SRAM banks across heads (partitioned by key MSBs / pipelined multiport banks) and add a differentiable **bank-conflict loss** penalizing simultaneous collisions so heads learn to spread accesses across banks!
     - **Fixed / Healthy Gating:** Re-explore write/read gating *without* the one-way softmax ratchet (e.g., soft/STE gate with straight-through gradient floor, or learned importance/eviction policy for the `2–4` set-associative ways!).

2. **Local Quadratic-in-Small-Window Baseline (Tiny XNOR Sliding Window, `W = 32 / 64 / 128`):**
   - Pay the quadratic cost ONLY over a very small fixed sliding window (`32–128` bytes/tokens) using pure **XNOR-popcount** (zero multipliers!), combined with global Hash SRAM.
   - Crucial question to answer: *Does paying tiny local quadratic attention actually help beyond our existing MultiScale Causal Conv + MinGRU, or is local syntax already captured?*

3. **Accuracy Reference Baselines (Make Sure We Aren't Leaving Quality on the Table!):**
   - **`Gated DeltaNet`** (`O(1)` linear matrix-state attention, as in `Qwen3.5-0.8B` — higher hardware cost due to dynamic `S_t · q_t` multipliers & full-state bandwidth, so it's our exact reference ceiling for `O(1)` recurrent attention!).
   - **Standard Full Soft Attention (`Qwen3`-style Transformer)** at exact iso-parameters as the upper-bound reference!

4. **Metrics to Track at Every Step:**
   - **Language modeling / compression:** Held-out `bpb` / perplexity on prose & code (e.g., FineWeb-Edu, code, `magnifica_humanitas`, `source_code`) AND **long-range associative recall / copy / retrieval accuracy** (where pure RNNs/MinGRUs fail and attention shines!).
   - **Hardware cost:** Exact SRAM KB/stream, bank count, ports/cycle, dynamic multipliers (target = `0`!), conflict rate %, and single-stream decode pipeline depth!

---

## 4. CRITICAL Resource Isolation & Environment Rules
- **DO NOT touch `windows-wsl` RTX 3080 Ti:** Pane `compression:0.0` is actively running the overnight/morning `23M` Clean Epoch 2 → `6.7M_2L` parallel Universal chain on the 3080 Ti.
- **DO NOT touch local GB10 GPU without checking `nvidia-smi` / Matt first:** Another Gemini session (`ML Tensor Compression Optimization`) has been using GB10.
- **Google Colab CLI is configured for GPU experiments:**
  - Binary: `/home/matt/compression/.colab_venv/bin/colab --auth=adc`
  - **ALWAYS wrap every Colab run in a `trap cleanup EXIT` that downloads results and runs `colab --auth=adc stop -s <name>` + `colab --auth=adc usage` so ZERO idle CUs ever burn!**
  - Use a distinct session name prefix (e.g. `hf_attn_*`) so there is zero collision with other sessions.
  - Always support BOTH native `bf16` (L4/A100, `torch.cuda.get_device_capability()[0] >= 8`) AND `fp16 + GradScaler` (T4 fallback, `bs=1` for `L=4096`), and pass `--timeout 1800` to `colab exec`.
  - Never use `timeout 45 colab new ...` (killing `colab new` mid-request can leave an orphaned Colab runtime!).
- **Communication style:** Matt reads on smart glasses — keep responses concise, scannable, and well-formatted with clickable `file://` links.
