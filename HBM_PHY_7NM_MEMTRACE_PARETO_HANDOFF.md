# Handoff Brief: Final Real-7nm HBM3E PHY Pure-Dense (`E=1`) Pareto on 100% Real Hardware Memory Traces (Intra-Workload + Leave-One-Workload-Out Inter-Workload CV)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression:0.0` (`%6`)**  
**Directive from Matt:** Pivot the final Pure In-Order Dense (`E = 1`, `sp65`, ZERO Multi-Stream MoE) HBM3E Pareto evaluation onto **100% real hardware memory traces** (no general-file corpus mixing), measuring **BOTH**:
1. **Intra-Workload Split** (contiguous `page_addr`-disjoint `80%` train / `16`-page guard / `20%` test across all 22 DynamoRIO LLC workloads), AND
2. **Inter-Workload Leave-One-Workload-Out (LOO-CV)** — holding out each individual workload `w ∈ 1..22` and training on the other `21` workloads, evaluated on `w`'s exact same `20%` test pages!

---

## 1. Source Data Already on Disk (`legion-wsl:/home/matt/arch_sim/traces/*.llctrc`)

All **22 real DynamoRIO LLC memory traces** (`6.9 GB` total, `321 MB` / `1.2M` miss records per workload) are already on `legion-wsl` (`/home/matt/arch_sim/traces/*.llctrc`) and verified to reconstruct **thousands of 100%-complete contiguous `4 KB` physical pages** (`50,489` + `53,988` = **`104,477` complete unique `4 KB` pages = `418 MB`** total across all 22 workloads!).

Binary record schema (`64`-byte file header, then `REC_DTYPE` array):
```python
REC_DTYPE = np.dtype([
    ("instr_count", "<u8"),
    ("line_addr", "<u8"),
    ("flags", "<u4"),
    ("valid_mask", "<u4"),
    ("data", "u1", (256,)),
])
```

### Exact Zero-Leakage, Non-Trivial, Content-Deduplicated Page Extraction (`build_hbm_real_mem_pages.py`)
For each of the 22 workloads:
1. Group records by `page_addr = (line_addr & ~255) >> 12` and sub-index `sub = (line_addr >> 8) & 15` (`valid_mask == 15`, latest occurrence per `256 B` superline).
2. Keep **ONLY 100%-complete `4 KB` physical pages** where all `16/16` `256 B` sub-lines are present.
3. **Mandatory 3-Filter Data Hygiene (Locked by Matt after forensic audit):**
   * **Filter A — Drop `npb_mg`** (`100.0%` all-zero `memset(0)` init trace → `0` non-trivial pages). Retain **`20` clean compressible workloads + `crypto_aes_sha256` = `21` clean workloads**.
   * **Filter B — Strip trivial zero/constant-fill pages** (handled in 1 cycle by hardware 1-bit zero/const bypass, NOT neural compute!): drop any page where `np.all(u32 == u32[0])` (all-zero, `0xffffffff`, `0xff102030`, etc.) OR any single byte makes up `≥ 95%` of the `4096` bytes. Record exact `trivial_page_pct` per workload in `manifest.json` as a separate hardware stat!
   * **Filter C — Content-deduplicate (`np.unique(nt_pages, axis=0)`) BEFORE the random `80/20` split (`np.random.default_rng(42)`)!** This guarantees **0% byte-identical `4 KB` page leakage** between train and test (`~51,700` content-unique non-trivial `4 KB` pages = `212 MB` total; verified clean `avg20` non-crypto classical baselines: `LZ4 ≈ 5.17 bpb / 1.55×`, `zstd -3 ≈ 3.73 bpb / 2.15×`, `zstd -19 ≈ 3.50 bpb / 2.29×`, and `crypto_aes_sha256 = 8.008 bpb` exact!).
   * **Train (`80%`):** `shuffled_unique_nt[:n_tr]`
   * **Test (`20%`):** `shuffled_unique_nt[n_tr:]` (assert zero content-hash overlap between train & test!).
4. **`512 B` test blocks** are sliced directly from the exact same `20%` test `4 KB` pages (`8 × 512 B` per `4 KB` page) so `4 KB` and `512 B` evaluations are 100% aligned!
5. Save clean per-workload `train_4kb.bin` and `test_4kb.bin` into `data/hbm_real_mem_pages/` (with `manifest.json` recording exact page counts, categories, and byte totals).
6. **Bonus Companion GPU-VRAM Eval Group (Zero-Shot):** Also evaluate all trained models & classical baselines on `4 KB` and `512 B` chunks from `/home/matt/compression/data/gpu_vram_suite/` (`llama3_real_weights_sample.npz` and `llama3_l0_kv_seq2048.npz`) — reported separately as **`GPU-VRAM (Llama-3)`**!

### Exact Reporting Aggregations (Match `arch_sim_real_traces_compression.json` Categories)
* **`avg_21_non_crypto`:** Unweighted mean across all 21 compressible workloads (`classic_graph`, `classic_fp`, `classic_int`, `modern_ai`, `modern_db_cloud`, `modern_media_bio`).
* **`avg_22_all`:** Unweighted mean across all 22 workloads including `crypto_aes_sha256` (directly verifies `bypass=1` zero-expansion behavior on incompressible pages!).
* **Per-Category Means:** `modern_ai` (4), `modern_db_cloud` (5), `modern_media_bio` (5), `classic_graph` (3), `classic_fp` (2), `classic_int` (2), `adversarial_crypto` (1), plus **`GPU-VRAM (Llama-3)`** (weights + KV).
* **Metrics per evaluation:** Bit-exact **`4 KB` Binary AC (bypass + 4 B header)** AND **`512 B` Binary AC (bypass + 2 B header)** — note `bpb` AND effective compression ratio (`8 / bpb`)!

---

## 2. Locked 5-Model Pure In-Order Dense (`E = 1`, `sp65`) Pareto Ladder

Every model uses `E = 1` Pure In-Order Dense, `sp65` ternary weights, **100% real memory traces** for training (balanced sampling across training workloads so small workloads like `vector_hnsw_rag` aren't drowned out by `genomics_minimap2`!):

1. **`#1 U0_K2_1L` (`14.6K`, `BitPar TCFF`, `8.5 mm²/TB @ 0.70 V`):** `48→96→2×52`, `K=2`, `ExactNorm + ShiftRescale`, `4.75 KB` ROM, `1.5 KB` (`128×2×(2,4)`) Copy SRAM.
2. **`#5a D1_K2_2L_6KB` (`76.8K`, `BitSer CSE`, `25.8 mm²/TB @ 0.70 V`):** `96→192→192→2×56`, `K=2`, `ExactNorm + ShiftRescale`, `5.51 KB` ROM, `6.0 KB` (`256×2×(2,3,4,6)`) Copy SRAM.
3. **`#5c D2_Dense_1L_HFV3` (NEW Midpoint, `~90K` params, `~65–85 mm²/TB @ 0.70 V`):** `1`-layer `HashFormerV3` (`d_model=80, d_ff=256, n_heads=8, key_bits=8, E=1`, `K=1`, `sp65`) — tests adding online `HashAttn + Conv1D + minGRU` adaptation into the sub-`100 mm²/TB` midpoint! *(Record exact `active_ternary_params`, `c32_zero_pct`, and `act_zero_pct` in JSON!)*
4. **`#6a D3_Dense_1L_d162` (`427K`, `BitSer CSE`, `228 mm²/TB @ 0.70 V`):** `1`-layer `HashFormerV3` (`d_model=162, d_ff=768, n_heads=8, key_bits=9, E=1`, `K=1`, `sp65`).
5. **`#7 D5_Dense_1L_d384` (`1.86M`, `BitSer CSE`, `676 mm²/TB @ 0.70 V`):** `1`-layer `HashFormerV3` (`d_model=384, d_ff=1536, n_heads=8, key_bits=10, E=1`, `K=1`, `sp65`).

---

## 3. Execution Stages & Milestone Reporting

### Stage 1 (Immediate, `~25–35 min` total — Report to `%408` as soon as done!):
1. **Extract `data/hbm_real_mem_pages/`** (`4 KB` contiguous pages + `512 B` slices, 80/20 + 16-page guard band) from all 22 `.llctrc` files.
2. **Classical Baselines on Exact Same `20%` Test Pages (`4 KB` + `512 B`, with bypass):**
   * `LZ4`, `zstd -3`, `zstd -19`, `zstd -19+D` (both intra-workload dictionary trained on all 22 train splits AND 22-fold LOO dictionaries trained on the other 21 workloads!).
3. **Intra-Workload Training (`100%` real memory traces) + `FT_BootClamp` (`f = 1.2% @ 3.0σ` & `f = 4.0% @ 2.5σ`, 10 seeds, `Y_ft = 99.95%`)** for all 5 models (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`).
   * Evaluate cleanly on all 22 test splits (`4 KB` & `512 B`) + `GPU-VRAM (Llama-3)`.
   * Export `sp65` ternary `.npz` packs to `results/hbm_phy_7nm_memtrace_npz/`.

### Stage 2 (Option C — Hybrid Inter-Workload CV: 22-Fold LOO on `U0/D1/D2` + Domain-Stratified 5-Fold on `D3/D5`):
* Train from scratch per fold (ZERO data leakage from held-out workload(s)!), balanced workload sampling, `400–600 MB` streaming passes (`~2–3` epochs over the `~190 MB` train pool — calibrate steps cleanly on fold 0 so `U0` is `~1 min/fold`, `D1` `~1.8 min/fold`, `D2` `~2.5 min/fold`, `D3` `~5 min/fold`, `D5` `~14 min/fold`).
* Save per-fold checkpoints/results incrementally (`resume`-safe JSON!) so partial results are never lost.
* Run in strict priority order (notifying `%408` after `U0+D1+D2` 22-fold LOO finish, and again when `D3+D5` 5-fold finish!):
  1. **`#1 U0_K2_1L`** — Full **22-fold LOO-CV** (`~22 min`) + **5-fold sanity check** (`~5 min`, confirming 22-fold LOO vs. 5-fold agreement!).
  2. **`#5a D1_K2_2L_6KB`** — Full **22-fold LOO-CV** (`~40 min`).
  3. **`#5c D2_Dense_1L_HFV3`** — Full **22-fold LOO-CV** (`~55 min`).
  4. **`#6a D3_Dense_1L_d162`** — **Domain-Stratified 5-Fold Inter-Workload CV** (`~25–30 min`, balanced across all 6 categories so all 22 workloads get 100%-unseen inter-workload scores!).
  5. **`#7 D5_Dense_1L_d384`** — **Domain-Stratified 5-Fold Inter-Workload CV** (`~1.1 hr`, exact same 5 balanced folds as `D3`).
* *(Tip: If both `legion-wsl` RTX 3080 and local GB10 GPU are idle, feel free to shard folds across both GPUs to double throughput!)*

---

## 4. Deliverables & Constraints

1. **Report:** `/home/matt/compression/HBM_PHY_7NM_MEMTRACE_PARETO_REPORT.md` (side-by-side Classical vs. Intra-Workload vs. Inter-Workload LOO + `3.0σ` `FT_BootClamp` tables at `4 KB` and `512 B`, per-category breakdown, and Llama-3 GPU VRAM table).
2. **Structured JSON:** `/home/matt/compression/results/hbm_phy_7nm_memtrace_pareto_results.json` (all 22 per-workload scores for every model & baseline, both Intra and Inter LOO, `4 KB` & `512 B`, plus `D2`'s exact hardware params & `c32_zero_pct`!).
3. **Preserve all existing files/JSONs untouched.** Do NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.
4. Notify `%408` via `tmux send-keys -t %408` after **Stage 1** completes, after **`U0/D1/D2` 22-fold LOO** completes, and upon final completion!
