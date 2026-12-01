# Handoff Brief — Weight-Compressibility & Learnable Structure Study (`W1.58`, `FP8`, `BF16`)

> **Session Mission:** Answer a fundamental, format-general scientific question cleanly and rigorously:
> **Can a neural network learn genuinely compressible *structural redundancy* in its weights (`W1.58` ternary, `FP8`, and `BF16`) without hurting task performance — strictly *beyond* sparsity or marginal-entropy collapse?**
>
> **Core Hypothesis to Test Directly in the Loss:** If we **reward conditional compressibility while actively punishing sparsity / marginal collapse** (i.e., minimizing $R_{\text{cond}}(W) - \beta H_0(W)$, directly maximizing **mutual information** $I(W_i; W_{\text{ctx}})$ across weights), does preventing the optimizer from taking the lazy "zero-out / variance-collapse" shortcut **alleviate quality degradation as compression increases**?

---

## 1. Why This Matters & The Core Research Question

In both general LLM checkpoint storage/bandwidth (`BF16` / `FP8`) and hard-coded silicon (`W1.58` CSE adder trees & Via Mask-ROM), standard SGD weights sit frustratingly close to their i.i.d. marginal entropy floor:
- On `Qwen3-0.6B-Base` `528 MB` `BF16` MLP weights (see `results/bf16_online_and_m3_exp.json`), exact lossless neural coding only beat 16-bit i.i.d. empirical weight entropy $H_0(B_1, B_0) = 5.2848\text{ bpb}$ by `-0.0266 bpb` (`5.2582` Total MDL), because standard SGD leaves the 7 low mantissa bits almost completely uncorrelated noise (`B0 = 7.78 bpb`).
- On `W1.58` ternary (`failed/weight-compression-vq`), naive regularizers (Hoyer, TV, fixed VQ) either barely moved ROM size or cheated by driving up `zero_pct` / collapsing capacity.

**Two Central Questions:**
1. **Format-General Structural Compressibility (`W1.58`, `FP8`, `BF16`):** Can training induce **genuine multi-weight structural correlations** (shared motifs, predictable 2D/channel/mantissa patterns, low-rank/factorized/CSE-shared structure) that push true lossless compressed weight size **far below $H_0(W)$** — not only in `W1.58` ternary, but in **`FP8` (`E4M3`/`E5M2`) and `BF16`** without imposing sparsity?
2. **Anti-Sparsity / Anti-Collapse Training Objective:** When you penalize weight compression rate $R_{\text{cond}}(W)$ naively, SGD takes the destructive shortcut of zeroing weights or shrinking dynamic range (reducing $H_0(W)$ and hurting accuracy). If we put the **iso-sparsity / anti-sparsity control directly into the loss function**:
   $$\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_{\text{rate}} \cdot R_{\text{cond}}(W) - \lambda_{\text{marg}} \cdot H_0(W) \quad \text{(or } +\lambda_{\text{sp}} \cdot \text{SparsityPenalty}(W)\text{)}$$
   Notice that for $\lambda_{\text{rate}} = \lambda_{\text{marg}}$, minimizing $R_{\text{cond}}(W) - H_0(W) = -I(W_i; W_{\text{ctx}})$ **explicitly rewards cross-weight mutual information while punishing marginal collapse / sparsity!** Does this shift the **Rate–Distortion Pareto frontier** upward (much less quality loss at high compression than unconstrained rate regularization)?

---

## 2. Current Champion Baseline & Prior Lessons (Do Not Repeat Dead Ends)

### Canonical Starting Point (All Local in `/home/matt/compression`)
- **Champion Model:** `HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1`
  - **Code:** `train_v2_canonical.py` (`PRESETS["6.7M_2L_SubLN"]`: `d=528, 2L, 16H, d_ff=1280, key_bits=9, val_bits=16, parallel_sub=True, subln=True, act_bits=5`)
  - **Checkpoint:** `results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt` (`26 MB` FP32; `1.25 MB` packed W1.58 ROM, `32 KB` SRAM, `35.8%` weight zeros)
  - **Verified Bit-Exact `O(1)` 1-Slot 4 KB AC Baseline (`results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1_results.json`):**
    - **Silesia-12:** `3.4078 bpb` (beats `zstd -19` + specialist 112 KB dict `3.4259`)
    - **Modern-7:** `2.8110 bpb` (`-1.007 bpb` / `1.36×` smaller than `zstd_spec 3.8184`)
    - **Orig-10:** `2.8080 bpb` (`-0.743 bpb` / `1.26×` smaller than `zstd_spec 3.5513`)
- **Unconstrained Exact CSE Baseline (`6.68M W1.58`, `analyze_23m_a5_cse.py` / `cse_ternary_study.py`):**
  - Naive non-zero ops: `4.451M` → Exact `B=4` CSE: `1.733M` adders/B → Exact `B=8` CSE: **`1.631M` adders/B** (`2.73×` reduction, `0.244 adds/param`, `~0.366 adds/NNZ`).
- **Canonical Fast Training Recipe & Next-Gen Base (`1L_RecThenPar_SubLN`):**
  - **100% `HardFromStep1` (`hs=1`, `hard_keys=True`, `null=8.6`, smooth STE `tau=0.80→0.25`, `bal_w=0.10`)** + **`SubLN` (`subln=True`)** + **`L=512`** (beat `L=1024` on all 4 test sizes `4KB/1KB/512B/256B` at `1.47×` speedup!).
  - **`SubLN` (`RMSNorm` before `w3` and `rec_out`)** is **mandatory** for all `W1.58 × A5` models — without it, `SwiGLU` squares outliers up to `>2,000` and destroys `A5` (`[-15,+15]`) precision (`-0.061 bpb` on `2.1M_Zybo`!).
  - **New Base Architecture (`1L_RecThenPar_SubLN`):** `Stage 1: Conv+MinGRU (d=744) → Stage 2: HashAttn || FFN` — identical `2`-stage (`5`-hop) latency, ~`30%` less recurrent state, `+60%` active buckets (`360.4/512`), **`-0.045 bpb` better** (`2.449` vs `2.494`). Full-corpus retraining of the new base checkpoints is gated on finalizing attention + `L`/`S`/block-size targeting; finish current Track 1–2 sweeps cleanly and apply the winning MI objective to the finalized base!

### What Already Failed (Inspect via `git show failed/weight-compression-vq:...` — Do NOT Check Out Branch in Main Workspace!)
- **Soft Hoyer + 2D-TV (`local_only_0.75`):** Saved only `4%` ROM (`1.592 → 1.519 bpw`, `+0.002 bpb`) — almost entirely explained by `zero_pct` rising `30.8% → 38.8%`, NOT non-zero structure!
- **Critical Hash-Key Trap:** Applying weight regularization to `q_proj` or `k_untied_proj` collapsed 23M hash buckets (`303 → 221`, Silesia `+0.35 bpb`). **Always exclude `q_proj` and `k_untied_proj` from weight-structure penalties**, and monitor `buckets/512` on every run!
- **Soft VQ Subsampling (4%/step):** Too weak to induce codebook snapping.
- **Naive Hard STE Block-VQ (`K=256/128/64±/32` on fixed 8-tuples):** Cost `+0.098` to `+0.287 bpb`. Iso-compute `2× 13M B=8 K=128±` (`2.330M` CSE adders, `2.479 bpb`) actually used **more** adders than unconstrained `6.7M` (`1.631M` adders, `2.496 bpb`), while `B=16` precompute (`2.40M` adders) dominated.

---

## 3. Mandatory Scientific Controls & Metrics (Separating Structure from Sparsity!)

Every experiment MUST log these **five decoupled metrics** alongside exact 1-Slot 4 KB AC `bpb` and `buckets/512`:

1. **Zero Sparsity (`zero_pct`) & Marginal i.i.d. Entropy $H_0(W)$ (Format-General!):**
   - **Ternary `W1.58`:** $H_0(W) = -\sum_{w \in \{-1,0,+1\}} p(w)\log_2 p(w)$ (`~1.563 bpw` at `35.8%` zeros).
   - **`FP8` (`float8_e4m3fn`):** Exact 8-bit i.i.d. symbol entropy $H_0(\text{byte})$ (`0..8 bpw`), plus near-zero fraction (`|w| < eps`) and effective exponent/mantissa bit utilization.
   - **`BF16`:** Exact 16-bit i.i.d. symbol entropy $\frac{1}{2}H_0(B_1, B_0)$ (`0..8 bpb`, baseline `~5.28 bpb` on Qwen3-0.6B MLP) — split into exponent byte $H_0(B_1)$ and conditional mantissa $H_0(B_0 \mid B_1)$!
   - **Rule:** Always plot **both** `Compressed_BPW` AND $\Delta_{\text{struct}} = H_0(W) - \text{Compressed\_BPW}(W)$ vs. task `bpb` so sparsity or bit-width truncation can NEVER masquerade as learned structure!
2. **True Structural Compression Gain ($\Delta_{\text{struct}} = H_0(W) - \text{Compressed\_BPW}(W)$):**
   measured using **both** classical compressors (`zstd -19` / `lzma -9`, testing row-major, col-major, Big-Endian `[B1, B0]`, and byte-plane layouts) **and** a neural/order-$k$ arithmetic coder over the quantized weights (e.g., `streaming_mdl_model.py` / `libarith_coder.so` for `BF16`/`FP8`!).
   - If a method only makes weights sparser or narrows their dynamic range, $\Delta_{\text{struct}} \approx 0$. A **real structural win** achieves large $\Delta_{\text{struct}}$ at preserved $H_0(W)$ and `< +0.01 bpb` task loss!
3. **Permutation Null Test ($\Delta_{\text{perm}}$):**
   - Measure `Compressed_BPW(W)` vs. `Compressed_BPW(random_shuffle(W))` (both entry-wise shuffle and column/row permutation). Confirms that compression comes from **true multi-weight correlation**, not marginal skew.
4. **Exact Hardware CSE Metric (`adds / NNZ` and `total_CSE_adders`):**
   - Run exact arbitrary-width CSE (`k = 2..8` Mailman + Signed Pairwise CSE, per `analyze_23m_a5_cse.py`) on the quantized ternary matrices.
   - Report **`adds_per_NNZ`** (strictly removing sparsity credit!) AND total `adds_per_byte`.
5. **Iso-Compressed-Bits Scaling Check:**
   - The ultimate proof of value: Does a **`2×` wider (`13M`) model** compressed down to the **exact same `1.25 MB` ROM** (and `≤ 1.63M` CSE adders) via learned non-zero structure **strictly beat** unconstrained `6.7M_2L_SubLN` on exact 1-Slot 4 KB AC?

---

## 4. Prioritized Experimental Roadmap

Run fast controlled ablations first on a clean 4-domain `6.7M_2L_SubLN` pilot (`1,200–2,500` steps @ `L=1024`, `HardFromStep1`, ~10–15 min/arm on GB10 or 3080 Ti), then promote any winning method to full 21.9 GB corpus (`1.5 GB` / 29-file 16-block exact AC eval).

### Track 1 — The Core Ablation: Reward Compression While Punishing Sparsity / Marginal Collapse
Directly test Matt's hypothesis across **3 weight formats** (`W1.58` ternary, `FP8` `e4m3fn`, and `BF16`) on a fast, clean controlled pilot (`6.7M_2L_SubLN` 4-domain `1,200–2,500` steps @ `L=1024`, ~10–15 min/arm):

Compare **three loss regimes** head-to-head across a sweep of compression strength $\lambda_{\text{rate}}$:
- **Regime A (Naive Rate Only):** $\mathcal{L}_{\text{task}} + \lambda_{\text{rate}} \cdot R_{\text{cond}}(W)$ *(baseline — lets SGD cheat via sparsity/variance collapse)*.
- **Regime B (Iso-Sparsity / Pinned Marginal):** $\mathcal{L}_{\text{task}} + \lambda_{\text{rate}} \cdot R_{\text{cond}}(W) + \lambda_{\text{pin}} \cdot (\text{zero\_pct}(W) - z_0)^2$ (or pinned marginal variance / $H_0(W) \ge H_{\text{target}}$).
- **Regime C (Active Anti-Sparsity / Mutual-Information Maximization):** $\mathcal{L}_{\text{task}} + \lambda_{\text{rate}} \cdot R_{\text{cond}}(W) - \lambda_{\text{marg}} \cdot H_0(W)$ (explicitly **punishing sparsity & marginal collapse** while rewarding conditional compressibility!).
  - **Key scientific test:** Plot **Task `bpb` vs. True `Compressed_BPW(W)`** for Regimes A, B, and C! Does **Regime C (reward compression + punish sparsity)** achieve **better task quality at the same compressed weight size** than Regime A — proving that blocking the lazy sparsity shortcut forces SGD into higher-quality, structured weight basins?

### Track 2 — Candidate Differentiable Structure Priors (For `W1.58`, `FP8`, and `BF16`)
1. **Joint Differentiable Neural Weight-Rate Estimator (Format-General — works for `W1.58`, `FP8`, AND `BF16`!):**
   - Train a tiny causal / masked 2D Conv or autoregressive **weight entropy model $q_\phi(W)$** alongside the task model:
     - For **`W1.58`**: 3-class cross-entropy $R_{\text{cond}}(W) = -\log_2 q_\phi(W_q)$ via soft-ternary / Gumbel-STE minus marginal entropy $H_0(W)$.
     - For **`FP8` / `BF16`**: conditional Gaussian / Mixture-of-Logistics or byte-level `[B1, B0]` rate model $q_\phi(W_{i,j} \mid W_{<i,j})$ (matching real Big-Endian `[B1, B0]` lossless coding!) minus marginal entropy $H_0(W)$ (or log-variance / spread floor so weights cannot collapse toward zero or a single quantization bin!).
     - **Huge question on `BF16` / `FP8`:** Can this push real lossless `BF16` weight compression far below `5.25 bpb` (e.g., `2.5–4.0 bpb` — making mantissas genuinely predictable from neighboring weights!) with **zero sparsity** and **zero task degradation**?
2. **Learned Factorized / Shared-Basis Weights (CSE-by-Construction for `W1.58`; Structured Low-Rank/Kronecker for `FP8`/`BF16`):**
   - Parameterize linear layers as $W \approx B \cdot S$ (block-shared $k=4..8$ basis columns learned end-to-end with STE, or Kronecker-Sum $W = \sum_i A_i \otimes B_i$) — directly matching CSE hardware while preserving full non-zero expressivity.
3. **Direct Signed-Pairwise CSE Overlap Loss (`W1.58` Sparsity-Neutral) & Spectral/Sinkhorn Neuron Co-Ordering:**
   - Maximize exact signed/unsigned cosine agreement among grouped columns/rows (`k = 4, 6, 8`) while punishing `zero_pct` growth; test periodic spectral/Sinkhorn hidden-neuron permutation during training so local 2D structure emerges without fighting random init.

### Track 3 — Iso-Compressed-Bits Scaling (`13M` Structured vs. `6.7M` Unconstrained)
- Take the winning structure method from Tracks 1–2 and train a **`2×` wider (`13M_2L_SubLN`)** model (`d=720, 2L, 16H, d_ff=1856`) in `W1.58` (and/or `FP8`/`BF16`) regularized down to the **exact same compressed ROM bytes** as unconstrained `6.7M_2L_SubLN` (`1.25 MB` for `W1.58`; iso-MB for `FP8`/`BF16`) without sparsity inflation!
- Measure whether learned non-zero structure gives a genuine Pareto jump on **compressed ROM bytes vs. task `bpb`** (and **exact CSE adders vs. task `bpb`** for `W1.58`).

### Track 4 — Macro-Friendly Channel Clustering (`k = 4 / 8`) *(Bonus tie-in to ASIC P&R)*
- Our OpenROAD P&R session (`MACRO_HANDOFF_BRIEF.md`) found that once `M4` StrongARM macros drop to `~0.48 fJ/MAC`, **inter-macro glue is `65–73%` of energy**, and valid `M4` widths are `k ∈ {2, 3, 4, 6, 8}`.
- Check whether co-clustering weights + activations into homogeneous `k=4/8` blocks reduces inter-macro reduction glue while keeping `bpb` flat.

---

## 5. Workspace, Git, and Compute Rules
- **Workspace:** `/home/matt/compression` (public GitHub repo `mjtomei/compression`, currently on `main`).
- **Git Safety (CRITICAL):** Multiple sessions share `/home/matt/compression`. **NEVER run `git checkout <branch>` in `/home/matt/compression`!** Read historical failed-experiment code via `git show failed/weight-compression-vq:<path>`, or create a separate `git worktree` in `/tmp` if you need a branch.
- **Public-Repo Hygiene:** Never commit `.pt` checkpoints, `.npz`, `.v`, `.log`, local IPs, Colab CU balances, or personal paths (all large artifacts are already in `.gitignore`).
- **Compute Coordination:** Before grabbing the local **NVIDIA GB10** or remote **RTX 3080 Ti**, check `nvidia-smi` (both locally and on remote) to verify no sibling session is currently using that GPU. If using Colab CLI (`.colab_venv/bin/colab --auth=adc`), always use a unique session name (e.g., `hf_wstruct_*`) and `trap cleanup EXIT` to auto-stop VMs.
- **Deliverables:**
  1. Controlled Rate–Distortion results JSON in `results/` across **`W1.58`, `FP8`, and `BF16`** comparing Regime A (naive rate), Regime B (iso-sparsity pinned), and Regime C (reward compression + punish sparsity / maximize $I(W_i; W_{\text{ctx}})$) — logging `bpb`, `buckets/512`, `zero_pct`, $H_0(W)$, `Compressed_BPW`, $\Delta_{\text{struct}}$, $\Delta_{\text{perm}}$, and (for `W1.58`) exact `adds/NNZ` & total CSE adders.
  2. Clear scientific verdict on **both** questions: (a) Does punishing sparsity/marginal collapse inside the loss alleviate quality degradation at high compression? (b) Can `W1.58`, `FP8`, and `BF16` weights learn genuine non-zero structural compressibility (`Δ_struct >> 0`) at `< +0.01 bpb` cost, and beat unconstrained models at equal compressed ROM bytes?
