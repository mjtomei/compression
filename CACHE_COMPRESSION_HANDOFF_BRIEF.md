# Handoff Brief — Ultra-Low-Latency (`2–15 ns`) Neural Cache-Line (`64 B`) & Memory-Block (`128 B`) Compression

> **Session Mission:** Turn our breakthrough `64 B` / `128 B` neural compression ratios (`2.05×–2.26×` vs `zstd`'s `1.10×–1.28×`!) into a **real hardware-viable L3/LLC/CXL/HBM/DRAM cache & memory-controller compressor** by crushing decode latency from `~200 ns` down to **`~2–15 ns` (`4–30` cycles)** using **parallel multi-step (`1/2/4/8`-pass) zero-multiplier `W1.58 × A4` (`ReLU²`) unrolled networks** + **parallel entropy coding**!

---

## 1. The Opportunity (Verified Numbers Already Measured)

Bit-exact `O(1)` 1-Slot Binary AC across all **29 real benchmark files** (`Silesia-12`, `Modern-7`, `Orig-10`, **including framing headers**):

| Granularity | **HashFormerV2 `6.7M` (64-step AR ceiling)** | **`zstd -19` Plain** | **`zstd -19` + `112 KB` Per-File Dict** | Ratio Win |
|---|---:|---:|---:|---|
| **`128 B` (2 cache lines)** | **`3.543 bpb` (`2.26×`)** | `6.248 bpb` (`1.28×`) | `5.012 bpb` (`1.60×`) | **`1.76×` smaller than `zstd` plain** (even beats `zstd @ 4 KB = 3.646`!) |
| **`64 B` (1 CPU cache line!)** | **`3.894 bpb` (`2.05×`)** | `7.240 bpb` (`1.10×`) | `6.159 bpb` (`1.30×`) | **`1.86×` smaller than `zstd` plain!** |

**Why standard `HashFormerV2` cannot be used directly for caches:**
1. **Autoregressive byte-by-byte decoding (`64` sequential steps!):** Even at 1 byte/cycle, `64` serial steps × `5–9` matmul hops + serial Binary AC takes `~150–300 ns` — **20–100× too slow** for L2/L3 cache (`~4–15 ns`) or CXL/DRAM memory controllers (`~15–50 ns`)!
2. **Way too large for an inline cache codec:** `6.7M` params (`1.24 MB`) is built for 4 KB storage/SSD blocks, whereas a cache-line compressor wants a **tiny `50K–500K` param fully-unrolled `W1.58 × A4` (`ReLU²`) datapath (`< 0.1–0.5 mm²`)** with **`0 KB` Hash SRAM**!

---

## 2. Core Research Tracks (What to Build & Measure)

### Track 1 — Classical Hardware Cache-Compression Baselines (Exact Lossless Round-Trip!)
Implement and benchmark clean, bit-exact Python/C implementations of the standard computer-architecture cache compressors on **`64 B` and `128 B` lines** across all 29 benchmark files (`Silesia-12`, `Modern-7`, `Orig-10` — especially `elf_x86_64`, `elf_arm64`, `real_bf16_w`, `sdrbench_fp`, `sqlite`, `code`, `prose`, `highres_img`) **plus** realistic pointer-rich / struct / tensor / activation 64 B memory traces:
1. **BDI (Base-Delta-Immediate — Pekhimenko et al., PACT '12):** Zero line, repeated 8B values, base + 1B/2B/4B deltas (`~1–2` cycle decompress!).
2. **FPC (Frequent Pattern Compression — Alameldeen & Wood):** 3-bit prefix codes for zero, 4/8/16-bit sign-extended, halfword-padded, repeated byte (`~3–5` cycles).
3. **BPC (Bit-Plane Compression — Kim et al., ISCA '16):** Delta + DBP + DBX bit-plane transform + run-length/symbol coding (`~5–10` cycles; strong on FP/weights!).
4. **C-Pack / LZ4 / `zstd -19` @ `64 B` & `128 B`** (software & dictionary references).
5. **HashFormerV2 `6.7M` AR (`3.894` @ 64 B, `3.543` @ 128 B):** Our exact neural accuracy ceiling!

### Track 2 — Parallel Multi-Step (`1 / 2 / 4 / 8`-Pass) Factorized Neural Predictors
Replace `64` serial steps with **`K ∈ {1, 2, 4, 8}` parallel passes** over the entire `64 B` cache line using tiny, ultra-shallow **`W1.58` Ternary × `A4` (`INT4`, `[-7,+7]`) + `ReLU²` + `SubLN`** unrolled MLPs / 1D-Convs / Cross-Word Mixers (`50K`, `150K`, `500K` params, **`0 KB` Hash SRAM**, **`0` multipliers**):
1. **`1`-Pass (Zero-Serial-Loop):**
   - Learned parallel decorrelating transform (e.g., byte-wise / word-wise learned mode selector + residual predictor) → parallel entropy code!
   - Or **Learned BDI++ / Hybrid Classical+Neural Mode Selector:** Pick best among BDI/BPC + tiny 1-pass neural residual coder (only 2-bit mode header!).
2. **`2`-Pass (Anchor → Parallel Fill, `~3–6 ns`!):**
   - **Spatial Anchor:** Encode `8` anchor bytes (`0, 8, 16, ..., 56` or first 8B word) in Pass 0 → 1 parallel neural forward pass predicts **all remaining `56` bytes simultaneously**!
   - **Byte-Plane / MSB-First (HUGE for 32-bit/64-bit pointers, ints, & BF16/FP32 tensors!):** Encode the high `1–2` bytes of every 4B/8B word in Pass 0 → 1 parallel neural pass predicts **all remaining low bytes simultaneously**!
3. **`4`-Pass (Hierarchical / Word-Lane, `~6–12 ns`!):**
   - **4-Byte-Lane Schedule:** Decode byte lane `3` (MSB of all 16×32-bit words in parallel) → lane `2` → lane `1` → lane `0` (`4` passes total for all `64` bytes!).
   - **Binary-Tree Spatial Refinement:** Decode `8` bytes → `8` midpoints → `16` midpoints → `32` final bytes (`4` passes!).
   - **4-Way Striped:** 4 independent 16-byte lanes or 4 interleaved strides.
4. **`8`-Pass (8-Way Parallel Word-by-Word / Byte-Stride, `~10–20 ns`!):**
   - Decode `8` bytes per pass (e.g., 8 parallel 8-byte words or 8 parallel lanes across a 64 B line) — check how close `8` passes gets to the `64`-pass autoregressive ceiling (`3.89 bpb`)!

### Track 3 — Ultra-Low-Latency Parallel Entropy Coders (No Serial Binary AC!)
Every single compression ratio MUST be **100% lossless round-trip verified (encode → decode bit-exact)** with **all framing/header bits included**, using hardware-parallel entropy coders:
1. **Parallel Residual Coding (Golomb-Rice / Exp-Golomb / Fixed Canonical Huffman on `y - ŷ` or `y ^ ŷ`):**
   - Neural network predicts **only `ŷ` (a single byte or small distribution parameter `k` per lane!)** instead of full 256-way softmax!
   - Residual `r = ZigZag(y - ŷ)` or `y ^ ŷ` is coded with a **1-cycle parallel Golomb-Rice / static Huffman encoder & parallel prefix-sum decoder** — **ZERO 256-way softmax, ZERO probability-table lookup, `~1–2 ns` decode!**
2. **Parallel Multi-Mode Canonical Huffman / Compact Top-K + Escape:**
   - Neural net outputs a tiny `4`-bit distribution ID (selecting among `16` pre-baked canonical Huffman tables) or top-`4` byte predictions (`2`-bit hit code) + residual escape!
3. **Parallel `8`-Lane / `16`-Lane `tANS` / `rANS`:**
   - Full distribution entropy coding (close to exact Shannon entropy of 256-way logits) decoded across `8–16` parallel ANS lanes in `4–8` cycles!

### Track 4 — Silicon Latency, Area, & Energy Pareto (Anchored to Real `ASAP7` P&R!)
Anchor hardware cost estimates directly to our verified OpenROAD + `ngspice 42` numbers from `MACRO_HANDOFF_BRIEF.md` & `README.md`:
- **Base `ASAP7` (`7 nm`, `0.7 V`) real P&R (`D2`):** `1.76 fJ/MAC`, `2.61 µm²/MAC` die area (`0.80 µm²/MAC` active), **`~1.0 ns` per `BitLinearA` stage** (scales to `~0.4–0.6 ns` at `3 nm`!).
- **Ultra-Low-Power `W1.58 × A4` (`INT4`) + `ReLU²` (`97.1%` exact `A4==0` sparsity, `0` SiLU LUTs, `0` multipliers):** **`~35–45%` lower energy/op (`~1.0 fJ/MAC`)** and **`~20–25%` smaller area (`~2.0 µm²/MAC`)**!
- **Target Hardware Envelopes:**
  - **L2 / L3 Cache Line Codec (`64 B`):** **`<= 4–10 ns` decode**, **`< 0.25–0.50 mm²`** (`100K–250K` ternary params), **`< 0.5–1.5 nJ` / 64 B line**, targeting **`>= 1.8–2.0×` compression (`<= 4.0–4.4 bpb`)** — crushing BDI/FPC/BPC!
  - **CXL / DRAM / HBM Memory-Controller Codec (`64 B` / `128 B`):** **`<= 10–25 ns` decode**, **`< 0.5–1.0 mm²`** (`250K–600K` ternary params), targeting **`>= 2.0–2.3×` compression (`<= 3.5–4.0 bpb`)**!

---

## 3. Proven Architectural Primitives to Reuse (Don't Re-Invent!)
- **`W1.58` Ternary × `A4` (`INT4`, `[-7,+7]`) + `ReLU²` + `SubLN` (`RMSNorm` right before output projections):** Proven in `legion_a4_and_copy2way_sweep.py` to hit **`97.1%` exact `A4==0` sparsity** with zero `SiLU` LUTs and zero outlier collapse!
- **`BigramEmb` (`512`-entry multiplier-free 2-byte XOR lookup):** Proven `-0.016 bpb` for `0` extra pipeline hops and `0` ternary MACs.
- **Data & Eval Paths (All Local in `/home/matt/compression/data/`):**
  - Universal corpus: `data/_corpus_v2_real_22gb.bin` (`21.9 GB`, or fast 120 MB subset)
  - Official 29 real files: `data/bench_v2/silesia/` (12 files), `data/bench_v2/heldout_*.bin` (7 modern files), and `TEST_FILES` in `delta_ternary_bench.py` (10 original files).

---

## 4. Deliverables & Compute Rules
1. **Clean Head-to-Head Pareto Table & Saved JSON (`results/cache_line_compression_pareto.json`):**
   - Exact lossless `64 B` and `128 B` compression ratio (`bpb` & `×` incl. framing headers),
   - Decompression latency (`cycles` & `ns` @ `7 nm` / `3 nm`),
   - Unrolled silicon area (`mm²`) and energy (`pJ / 64 B line`),
   - Comparing: **BDI, FPC, BPC, `zstd -19`, `1/2/4/8`-pass `W1.58 × A4` parallel neural codecs** (residual Golomb-Rice / parallel Huffman / parallel ANS), and **`64`-pass `HashFormerV2` ceiling**!
2. **Compute Resources:**
   - **`legion-wsl` RTX 3080 (`10.7 GB` `bf16 + compile`):** Currently **FREE** — great for fast `50K–500K` model sweeps (check `nvidia-smi` first; remember SSH rule: use `bash -s <<'EOF' ... EOF`, never single quotes inside Windows `cmd.exe`!).
   - **Google Colab CLI (`.colab_venv/bin/colab --auth=adc`):** Shared account available; use unique `hf_cache_*` session names with `trap cleanup EXIT` to auto-stop VMs.
   - **Respect other GPUs:** Local GB10 is used by pane `2.0` (`weight-structure`); `windows-wsl` RTX 3080 Ti is used by pane `0.0` (check `nvidia-smi` before touching).
3. **Git & Public-Repo Hygiene:**
   - Workspace `/home/matt/compression` is on public repo `mjtomei/compression` (`main`). **NEVER run `git checkout <branch>`** (other active panes share this tree).
   - Never commit `.pt`, `.log`, `.npz`, `.v`, LAN IPs, Colab CU balances, or personal paths.
   - Keep updates concise, scannable, and glasses-friendly with clickable `file://` links!
