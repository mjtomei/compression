# Handoff Brief — Architectural Simulation & Real Memory-Trace Benchmarking for Ultra-Low-Latency Neural Cache-Line Compression (`64 B` / `128 B` / `256 B` LLC & CXL/DRAM)

> **Session Mission:** Build the real **architectural simulation & real memory-trace evaluation** track comparing our ultra-low-latency parallel **`W1.58 × A4` (`ReLU² + SubLN`)** cache-line compressors (`NanoCache-4C` `4–5` cyc, `4P-WordLaneLE` `8–20` cyc, `8P-Stride8`, and `2`-bit Hybrid `BDI + BPC + Neural`) head-to-head against **BDI, FPC, C-Pack, BPC, EBPC, FP-XOR, SC² (ISCA '14), and HyComp (ISCA '15)** across **real open-source computer-architecture & modern AI/server workloads** at **`64 B`, `128 B`, and `256 B` LLC cache-line sizes**!

---

## 1. Context & What Pane `3.0` (Training & Codec Track) Has Already Built

All of the following exact, **100% bit-exact lossless round-trip verified** C/Python codecs & hardware models are already in `/home/matt/compression/` for you to reuse directly:
- **`cache_classical_codecs.c` (`libcache_classical.so`):** Bit-exact `BDI` (PACT '12, 2-base), `FPC` (ISCA '04), `BPC` (ISCA '16, 64-bit planes supporting `64 B / 128 B / 256 B`), `C-Pack` (TVLSI '10), and `LZ4-Block`.
- **`bench_sc2_huffman.py`:** Bit-exact `SC²-Byte-Univ`, `SC²-Byte-Adapt`, and `SC²-Word32` (Arelakis & Stenström, ISCA '14 — top-1024 32-bit VFT + canonical Huffman).
- **`bench_hycomp_and_fp.py`:** Bit-exact `FP-XOR` (Gorilla/Chimp float XOR), `EBPC` (Cavigelli et al., TCAD '19 — zero-bitmap + BPC), `HyComp-ZeroProf` (`{BDI, EBPC, C-Pack}`), and `HyComp-ISCA15` (Arelakis et al., ISCA '15 — `{BDI, EBPC/FP-XOR, SC²-Word32}`).
- **`cache_entropy_coders.c` (`libcache_entropy.so`):** Bit-exact parallel `GR-Sub`, `Huff16-Top4`, `Huff16-Top16` (`1`-cycle 12-bit LUT, `0` flush tax), and `1/2/4/8`-lane multiplier-free bit-renorm `tANS`.
- **`cache_silicon_model.py`:** Verified `ASAP7` (`7 nm`) & `3 nm` latency (`ns` & cycles @ `2 GHz`), unrolled area (`mm²`), and energy (`nJ/line`, reporting BOTH mixed-macro `D2` `1.76 fJ/MAC` and pure-digital `B2` `4.01 fJ/MAC` scaled for `W1.58 × A4 + ReLU²`).
- **Trained `W1.58 × A4` parallel neural models & results (actively completing in Pane `3.0`):**
  - `train_cache_neural.py`, `train_cache_phase2_and_nano.py`, `train_cache_memmix.py`, `eval_hybrid_checkpoints.py`
  - Headline `64 B` results so far (`Avg29` real files, zero profiling, zero SRAM):
    - `NanoCache-4C` (`4–5` cyc, `18K–59K` ternary, `93%` `A4==0`): `5.90–6.07 bpb` (`1.32–1.36×`) — beats `HyComp-ZeroProf` (`6.09`), `EBPC` (`6.22`), `BPC` (`6.38`), `SC²-Univ` (`6.58`), `C-Pack` (`6.73`), `FPC` (`6.97`), `BDI` (`6.98`)!
    - `8P-Stride8 500K` (`Huff16-Top16` / `tANS-1L`): **`4.97 bpb (1.61×)`** / **`4.78 bpb (1.67×)`** — pure neural already beats adaptive `HyComp-ISCA15` (`5.02 bpb`)!
  - Final consolidated Pareto & trained checkpoints will land in `results/cache_line_compression_pareto.json` (plus checkpoints synced from `legion-wsl`).

---

## 2. Core Research Plan (What You Own)

### Phase 1 — Gather Open Benchmarks Used by Competing Works + Modern Workloads
Assemble a clean, reproducible benchmark suite (`data/arch_benchmarks/`) covering BOTH classic cache-compression benchmarks AND modern 2024–2026 memory-bound workloads (check what is already installed locally or quick to build from open-source repos):
1. **Classic Competing-Work Benchmarks (open equivalents of BDI/FPC/BPC/SC²/HyComp/EBPC suites):**
   - **Graph / Pointer-Chasing (SPEC `mcf` / `omnetpp` / Graph500):** **GAPBS** (BFS, PageRank, SSSP, Connected Components on Kronecker/road graphs — massive LLC miss & pointer/CSR traffic!).
   - **Scientific / Floating-Point (SPEC FP / Rodinia / BPC ISCA '16):** **NPB (NAS Parallel Benchmarks)** (`CG`, `MG`, `BT`, `FT`, `IS`) and/or **MiniFE / XSBench / Lulesh / BlackScholes** (FP32/FP64 arrays & stencils!).
   - **Integer / Compiler / Compression (SPEC INT):** Real `gcc`/`clang` compiling C code, `sqlite3` analytical/transactional queries, `zstd`/bzip2 workloads, `python3` interpreter execution.
2. **Modern Workloads (High-Impact 2024–2026 LLC / CXL / HBM Pressure):**
   - **AI / LLM Inference & Training:** Real PyTorch CPU / `llama.cpp` / Transformer inference (`BF16`/`FP32` activations, KV-cache, attention/MLP weights — real memory traffic, not synthetic!).
   - **In-Memory DB / Key-Value / Analytics:** `SQLite` / `DuckDB` / `RocksDB` or `Redis`-style B-tree + columnar table scans + JSONL parsing.
   - **Image / Video / Audio (HUGE Unified-Memory / Display / DSP LLC Traffic!):**
     - **Video & Framebuffers:** Real `ffmpeg` / `dav1d` (AV1) / `x264` decode & encode working buffers (`YUV420`/`RGBA8` raw reference frames, motion-compensated macroblocks — classical BDI/SC² fail badly on pixel gradients while neural crushes them, just like our `highres_img`: `5.12` vs `BPC 6.25` / `SC² 7.56`!).
     - **Audio / Speech DSP:** Real `PCM16`/`FP32` waveforms, `ffmpeg` STFT/resampling, and `whisper.cpp` ASR mel-spectrogram + encoder activations (`SC²` gets `7.86 bpb` on `audio_pcm16`!).
   - **Vector Search / RAG (`FAISS` / `HNSW`):** `BF16`/`FP32`/`INT8` embedding lookups + HNSW graph adjacency lists (top 2026 CXL memory-expansion workload!).
   - **Genomics / Bioinformatics (`minimap2` / `FASTQ` / FM-index):** Massive LLC-thrashing DNA/suffix-array workloads (high byte-level predictability where BDI/BPC struggle).
   - **Columnar Analytics & Tagged-Pointer Runtimes (`DuckDB` / `Arrow` / `Python`/`V8`):** Mixed UTF-8 strings, bit-packed columns, and tagged pointers.

### Phase 2 — Real Data-Bearing Memory Trace Capture (`64 B`, `128 B`, `256 B` Payloads!)
**Critical requirement:** Standard address-only traces (plain ChampSim) CANNOT simulate real data-dependent compression (`BDI`, `FPC`, `BPC`, `SC²`, `HyComp`, or neural codecs) — we need **real memory traces containing BOTH (cycle/instr, R/W, virtual/physical address) AND the actual `64 B` / `128 B` / `256 B` data payload**!
- Evaluate & pick the cleanest fast capture mechanism on this Linux ARM64/GB10 host (check `uname -m` first — note this host is likely `aarch64` GB10 Grace Blackwell!):
  - **Option A — `gem5` SE-Mode (Gold Standard!):** Check if `gem5` is installed or fast to build; `gem5` natively supports `BaseCacheCompressor` (`BDI`, `FPC`, `C-Pack`, `BPC`, `FPCD`) with real cache-line data payloads AND cycle-accurate O3CPU + Ruby/Classic LLC + DDR5/HBM/CXL memory!
  - **Option B — QEMU TCG Memory-Trace Plugin / DynamoRIO / Custom `ptrace`+`/proc/<pid>/mem` Page/LLC Sampler + Fast C++ Cycle-Accurate Compressed-LLC Simulator:**
    - Capture real data-bearing LLC access traces (e.g., via **QEMU TCG plugin** emitting `(instr_count, is_write, addr, 64B/256B line_data)` binary trace streams, PLUS live `/proc/<pid>/mem` heap/stack/mmap snapshots for fast steady-state ratio sweeps!).
    - Build a blazing-fast, verified **C++ Trace-Driven Compressed-LLC + CXL/DRAM Architectural Simulator** modeling:
      - **Decoupled Compressed Cache (DCC / Skewed / VSC / 8B-sector tag-data decoupled LLC)** — the exact hardware cache organization from BDI (PACT '12), SC² (ISCA '14), and HyComp (ISCA '15)!
      - **Three LLC line granularities:** **`64 B`**, **`128 B`**, and **`256 B` superline LLC** (testing Matt's exact `256 B` LLC hypothesis — measuring fragmentation vs compression ratio vs bandwidth vs false-sharing/spatial locality!).
      - **Exact per-codec decompression latency** (`1–2` cyc BDI, `3–5` cyc FPC, `1–5` cyc HyComp, `5–10` cyc BPC/EBPC, `4–5` cyc `NanoCache-4C`, `8–22` cyc `4P/8P` Neural, + `1`-cycle BDI fast-path in Hybrid Neural!).
      - **Exact effective LLC capacity (`×`), LLC MPKI, DRAM/CXL memory traffic (`bytes/kilo-instr`), estimated IPC / AMAT (Average Memory Access Time), and total LLC + DRAM energy (`pJ/access`)!**
- **Bonus synergy with Pane `3.0`:** Save clean, real captured `64 B` / `128 B` / `256 B` memory-trace snapshots (`data/real_mem_traces/*.bin`, split cleanly into train vs held-out eval workloads!) so Pane `3.0` can ALSO train & verify our neural codecs on 100% real process memory payloads!

### Phase 3 — Head-to-Head Architectural Simulation Results & Closed-Loop Simulator Feedback!
1. **Closed-Loop Simulator Feedback Export (`results/sim_feedback_critical_lines.npz`) — Coordinate with Pane `3.0`!**
   - Matt specifically wants to test **simulator-in-the-loop & reconfigurable neural training** targeting **capacity-critical / quantized-threshold lines** (not uniform compression ratio!):
     - Specifically: lines that are currently incompressible or miss a useful **sector quantization threshold** (`8B`/`16B`/`32B` half-line buddy pairing), AND lines that **could** fit into a cache set's remaining sectors **specifically when neighbor lines in the same LLC set are incompressible**!
   - Please add a clean feedback exporter to your compressed-LLC simulator writing `results/sim_feedback_critical_lines.npz` with:
     - `lines_u8`: `[N, L]` (`uint8`, the exact `64B`/`128B`/`256B` cache lines involved in capacity evictions / failed sector packing),
     - `target_bits`: `[N]` (`int32`, exact hardware bit budget needed to cross the next useful sector quantum or fit alongside the set's incompressible neighbors),
     - `current_bits`: `[N]` (`int32`, current compressed bit length),
     - `miss_weight`: `[N]` (`float32`, eviction/MPKI criticality weight),
     - `workload_id`: `[N]` (`int32`) + `meta.json` mapping workload names.
   - Pane `3.0` is building `train_cache_reconfig_threshold.py` to ingest `results/sim_feedback_critical_lines.npz`, fine-tune/reconfigure a tiny SRAM-backed `NanoCache-4C` (`4–12 KB` config!) or `4P/8P` codec on those exact capacity-critical & threshold-boundary lines, and hand back the reconfigured codec so you can re-simulate and measure the exact **effective LLC capacity, MPKI, and IPC lift**!
2. **`results/arch_sim_real_traces_compression.json`:** Exact bit-verified compression ratio (`bpb`, `×`, `8B`/`16B`/`32B`-sector effective LLC capacity) across ALL captured real workloads at `64 B`, `128 B`, and `256 B` for **BDI, FPC, C-Pack, BPC, EBPC, SC², HyComp-ZeroProf, HyComp-ISCA15, our `NanoCache-4C` (`4–5` cyc), `4P/8P` Neural, and Hybrid `BDI + BPC + Neural`**.
3. **`results/arch_sim_llc_performance.json`:** Cycle-accurate / trace-driven LLC architectural simulation results (`64 B`, `128 B`, `256 B` LLC — e.g., 4 MB / 8 MB / 16 MB LLC + DDR5 & CXL memory latency tiers), **explicitly including our 3-Tier Adaptive Eviction-Bound LLC Policy (Matt's favored policy!):**
   - **Tier 0 (Hot MRU ways, `0` cycles):** Stored uncompressed — zero decode penalty on hot reuse hits!
   - **Tier 1 (Warm ways, `1–5` cycles):** `BDI` (`1` cyc) / `NanoCache-4C` (`4–5` cyc) when fast compression crosses `2×`/`4×`.
   - **Tier 2 (Cold / Eviction-Bound Victim Ways, `15–40` cycles):** Deep/serial neural compression (`8P-Stride8` / `HashFormerV2` AR, `1.6×–2.05×`) invoked **ONLY on eviction-bound cold lines** (gated by an **Alameldeen-Wood ISCA '04 Global Compression Predictor (GCP)** counter so deep compression only runs when capacity-bound!). On a hit to a Tier-2 line, pay `~20–40` cycles instead of a `250–400`-cycle DRAM/CXL miss AND **promote the decompressed line back into an uncompressed MRU way** so subsequent hits pay `0` cycles!
   - Report across all policies & competitors:
   - **LLC MPKI reduction (`%`)**,
   - **Effective LLC capacity (`×`)**,
   - **Off-chip DRAM / CXL bandwidth reduction (`%`)**,
   - **AMAT (`cycles`) & IPC Speedup (`%`)** (showing exactly when extra decode cycles of `4P/8P` neural vs `4`-cycle `NanoCache-4C` vs `1–5`-cycle `HyComp` pay off!),
   - **System Energy (`LLC + codec + DRAM/CXL`)** anchored to `ASAP7` `D2` & `B2` P&R numbers!

---

## 3. Compute, Resource & Git Hygiene Rules (CRITICAL!)
1. **CPU-ONLY (Primary Build & Simulation Host: `windows-wsl` — Ryzen 9 5950X, 32 threads, `93 GiB` RAM, x86_64!):**
   - **Recommended:** Run heavy benchmark compilation, trace capture (`gem5` / `QEMU` / `DynamoRIO` / `Pin`), and C++ architectural simulations on **`windows-wsl` CPU** (lots of free RAM and 32 fast x86_64 threads!).
   - **Exact SSH rule for `windows-wsl`** (NEVER put single quotes inside Windows `cmd.exe`):
     - Run commands: `ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o BatchMode=yes -o RemoteCommand=none -o RequestTTY=no windows-wsl "wsl -d Ubuntu-24.04 -- bash -s" <<'EOF' ... EOF`
     - Copy files: `tar -cf - -C /home/matt/compression <files> | ssh -o BatchMode=yes -o RemoteCommand=none -o RequestTTY=no windows-wsl "wsl -d Ubuntu-24.04 --cd /home/matt/compression -- tar -xf -"`
   - **DO NOT touch ANY GPUs!**
     - **DO NOT use `windows-wsl` RTX 3080 Ti GPU** (pane `0.0` is actively using it — CPU-only on `windows-wsl`!).
     - **DO NOT use local GB10 GPU** (pane `2.0` uses it).
     - **DO NOT use `legion-wsl` RTX 3080** (pane `3.0` is actively running neural training & verification there).
2. **RAM safety on local GB10 (if running anything locally):** Keep `MemAvailable >= 12 GiB` (`< 90%`). Wrap heavy local tasks in `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0`.
3. **Git & Public-Repo Hygiene:**
   - `/home/matt/compression` is on public repo `mjtomei/compression` (`main`). **NEVER run `git checkout <branch>`** (other active panes share this exact working tree!).
   - Never commit `.pt`, `.log`, `.npz`, large trace `.bin` files, LAN IPs, or personal paths.
4. **Communication:** Matt reads on **glasses** — keep replies concise, scannable, and use clickable `file://` links!
