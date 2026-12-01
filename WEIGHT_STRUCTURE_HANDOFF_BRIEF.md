# Handoff Brief — Weight-Compressibility & Learnable Structure Study (`HashFormerV2`)

> **Session Mission:** Answer one fundamental scientific question cleanly and rigorously:
> **Can a neural network learn genuinely compressible *structural redundancy* in its `W1.58` ternary weights without hurting task performance — strictly *beyond* trivial zero-sparsity gains?**

---

## 1. Why This Matters & The Core Research Question

In hard-coded silicon (`HashFormerV2` and our Two-Tier Hard-Coded Silicon stack), weights are either baked directly into **Common Subexpression Elimination (CSE) adder trees** (Tier 1: fully unrolled logic) or packed into **on-chip Via Mask-ROM** (Tier 2: zero-HBM frontier chip).

Previously, we ran a quick weight-compression sweep (archived on git branch `failed/weight-compression-vq`) and dropped training-time weight compression for practical runs because naive regularizers failed. However, the deeper scientific question remains **wide open**:

1. **Zero-Sparsity Confound:** Almost all "weight compression" penalties (L1, Hoyer, pruning) reduce bits-per-weight simply by increasing `zero_pct` (lowering i.i.d. ternary entropy $H_0(p_{-1}, p_0, p_{+1})$).
2. **The True Question:** If we **hold `zero_pct` fixed** (or subtract out the i.i.d. marginal entropy $H_0(W)$), can training induce **genuine multi-weight structural correlations** — shared subexpressions, reusable row/column motifs, low-rank/Kronecker/codebook structure, or higher-order mutual information across weights — that meaningfully shrink **true compressed ROM bytes** AND/OR **exact CSE adder count per non-zero weight** with **`~0` task bpb loss**?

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
- **Canonical Fast Training Recipe (Proven on GB10 & 3080 Ti):**
  - **100% `HardFromStep1` (`hs=1`, `hard_keys=True`, `null=8.6`, smooth STE `tau=0.80→0.25`, `bal_w=0.10`)** + **pure `L=1024` (`l4096_steps=0`)** + **`SubLN` (`subln=True`)**.
  - `SubLN` (`RMSNorm` before `w3` and `rec_out`) is **mandatory** on `parallel_sub=True` + `A5` — without it, `SwiGLU` squares outliers up to `>2,000` and destroys `A5` (`[-15,+15]`) precision after ~15k steps.

### What Already Failed (Inspect via `git show failed/weight-compression-vq:...` — Do NOT Check Out Branch in Main Workspace!)
- **Soft Hoyer + 2D-TV (`local_only_0.75`):** Saved only `4%` ROM (`1.592 → 1.519 bpw`, `+0.002 bpb`) — almost entirely explained by `zero_pct` rising `30.8% → 38.8%`, NOT non-zero structure!
- **Critical Hash-Key Trap:** Applying weight regularization to `q_proj` or `k_untied_proj` collapsed 23M hash buckets (`303 → 221`, Silesia `+0.35 bpb`). **Always exclude `q_proj` and `k_untied_proj` from weight-structure penalties**, and monitor `buckets/512` on every run!
- **Soft VQ Subsampling (4%/step):** Too weak to induce codebook snapping.
- **Naive Hard STE Block-VQ (`K=256/128/64±/32` on fixed 8-tuples):** Cost `+0.098` to `+0.287 bpb`. Iso-compute `2× 13M B=8 K=128±` (`2.330M` CSE adders, `2.479 bpb`) actually used **more** adders than unconstrained `6.7M` (`1.631M` adders, `2.496 bpb`), while `B=16` precompute (`2.40M` adders) dominated.

---

## 3. Mandatory Scientific Controls & Metrics (Separating Structure from Sparsity!)

Every experiment MUST log these **five decoupled metrics** alongside exact 1-Slot 4 KB AC `bpb` and `buckets/512`:

1. **Zero Sparsity (`zero_pct`) & Marginal i.i.d. Entropy $H_0(W)$:**
   $$H_0(W) = -\sum_{w \in \{-1, 0, +1\}} p(w)\log_2 p(w) \quad (\text{bits/weight})$$
   - For `35.8%` zeros (symmetric `±1`), $H_0(W) \approx 1.563\text{ bpw}$.
   - **Rule:** Either **pin `zero_pct`** (via a soft target-hinge penalty around `35.8% ± 1%`) OR compare strictly on the **iso-sparsity curve** so sparsity can NEVER masquerade as structure!
2. **True Non-Zero Structural Compression Gain ($\Delta_{\text{struct}}$):**
   $$\Delta_{\text{struct}} = H_0(W) - \text{Compressed\_BPW}(W)$$
   measured using **both** `zstd -19` / `lzma -9` (row-major, col-major, and bitplane-packed) **and** a fast neural/order-$k$ arithmetic coder over ternary weights.
   - If a method only makes weights sparser, $\Delta_{\text{struct}} \approx 0$. A **real structural win** achieves large $\Delta_{\text{struct}} > 0.25\text{–}0.80\text{ bpw}$ at constant `zero_pct` and `< +0.01 bpb` task loss!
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

### Track 1 — Direct Differentiable Structure Losses (At Fixed `zero_pct ≈ 35.8%`)
1. **Learned Factorized / Shared-Basis Ternary Weights (Differentiable Mailman / CSE-by-Construction):**
   - Parameterize linear layers as $W \approx B \cdot S$ where $B \in \{-1,0,+1\}^{M \times r}$ or block-shared basis columns ($k=4..8$) are learned end-to-end with STE, or **Low-Rank + Sparse Ternary** / **Kronecker-Sum Ternary** ($W = \sum_i A_i \otimes B_i$).
   - Unlike frozen post-hoc VQ codebooks, the network *co-adapts its representation* to a compact shared subexpression basis!
2. **Differentiable Neural Weight-Rate Penalty (True Rate-Distortion / Hyperprior Compression):**
   - Train a tiny causal / masked 2D Conv or Transformer **weight entropy model $q_\phi(W)$** jointly with the compressor:
     $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{data}) + \lambda_{\text{rate}} \cdot \underbrace{\big(-\log_2 q_\phi(W_q)\big)}_{\text{true MDL rate of } W} + \lambda_{\text{iso}} \cdot \big(\text{zero\_pct}(W_q) - 0.358\big)^2$$
   - Because `zero_pct` is pinned at `35.8%`, the ONLY way to reduce $-\log_2 q_\phi(W_q)$ is to organize non-zero `±1` weights into genuinely predictable 2D/block motifs!
   - Also test **Gumbel-Softmax / soft-ternary** gradients into $q_\phi$ vs. STE so gradients flow cleanly through the rate loss.
3. **Direct Signed-Pairwise CSE Overlap Loss (Hardware-Exact, Sparsity-Neutral):**
   - Maximize exact signed/unsigned cosine agreement among grouped columns/rows (`k = 4, 6, 8`) while pinning `zero_pct` — directly driving down `adds / NNZ` without collapsing into identical degenerate rows (pair with a diversity/orthogonality floor across groups!).
4. **Row/Column Permutation Co-Optimization (Spectral / Sinkhorn Ordering):**
   - Remember neural weights are invariant to hidden-neuron permutations (`P` on `w12` rows + `w3` cols, and `P` on `d_model`!).
   - Test whether periodic spectral/TSP/Sinkhorn neuron reordering *during* training lets local 2D structure / CSE sharing emerge naturally without fighting random initialization!

### Track 2 — Iso-Compressed-Bits Scaling (`13M` Structured vs. `6.7M` Unconstrained)
- Take the winning structure method from Track 1 and train a **`13M_2L_SubLN`** model (`d=720, 2L, 16H, d_ff=1856`) regularized down to **`≤ 1.25 MB` compressed ROM** (at pinned `35.8%` zeros!) vs. unconstrained `6.7M_2L_SubLN` (`1.25 MB` ROM).
- Measure whether learned non-zero structure gives a genuine Pareto jump on **compressed ROM bytes vs. bpb** and **exact CSE adders vs. bpb**!

### Track 3 — Macro-Friendly Channel Clustering (`k = 4 / 8`) *(Bonus tie-in to ASIC P&R)*
- Our OpenROAD P&R session (`MACRO_HANDOFF_BRIEF.md`) found that once `M4` StrongARM macros drop to `~0.48 fJ/MAC`, **inter-macro glue is `65–73%` of energy**, and valid `M4` widths are `k ∈ {2, 3, 4, 6, 8}`.
- Check whether co-clustering weights + activations into homogeneous `k=4/8` blocks reduces inter-macro reduction glue while keeping `bpb` flat.

---

## 5. Workspace, Git, and Compute Rules
- **Workspace:** `/home/matt/compression` (public GitHub repo `mjtomei/compression`, currently on `main`).
- **Git Safety (CRITICAL):** Multiple sessions share `/home/matt/compression`. **NEVER run `git checkout <branch>` in `/home/matt/compression`!** Read historical failed-experiment code via `git show failed/weight-compression-vq:<path>`, or create a separate `git worktree` in `/tmp` if you need a branch.
- **Public-Repo Hygiene:** Never commit `.pt` checkpoints, `.npz`, `.v`, `.log`, local IPs, Colab CU balances, or personal paths (all large artifacts are already in `.gitignore`).
- **Compute Coordination:** Before grabbing the local **NVIDIA GB10** or remote **RTX 3080 Ti**, check `nvidia-smi` (both locally and on remote) to verify no sibling session is currently using that GPU. If using Colab CLI (`.colab_venv/bin/colab --auth=adc`), always use a unique session name (e.g., `hf_wstruct_*`) and `trap cleanup EXIT` to auto-stop VMs.
- **Deliverables:**
  1. Controlled iso-sparsity results JSON in `results/` (`bpb`, `buckets/512`, `zero_pct`, $H_0(W)$, `Compressed_BPW`, $\Delta_{\text{struct}}$, $\Delta_{\text{perm}}$, exact `adds/NNZ`, total CSE adders).
  2. Clear scientific verdict: **Yes/No — can non-zero compressible weight structure be learned at `< +0.01 bpb` cost, and does a `2×` wider structured model beat unconstrained `6.7M_2L_SubLN` at equal compressed ROM / CSE adders?**
