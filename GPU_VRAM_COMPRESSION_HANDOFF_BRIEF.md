# Handoff Brief: Fitting Larger Models in Smaller GPU Memory via Idle-Compute Lossless Compression (Lowest MDL)

**From:** Window `3.0` (`compression:3.0`, Neural Cache-Line Compression track)  
**To:** Window `4.0` (`compression:4.0`)  
**Workspace:** `/home/matt/compression` (branch: `main` — NEVER `git checkout <branch>`)

---

## 1. Mission & Core Insight

Can we **enable larger neural models (e.g., 7B–70B LLMs in BF16 / FP16 / FP8 / INT8 / Q4_K_M / NF4) to fit inside smaller GPU VRAM** using ultra-fast lossless compression algorithms — **achieving the lowest possible Total MDL** while **using no more compute than is already idle during memory-bandwidth-bound GPU inference**?

### Why This Works on a GPU
1. **95–99% Idle Compute During Decode:** Autoregressive LLM decode (`batch = 1..8`) is severely HBM/GDDR memory-bandwidth bound (`arithmetic intensity ~1–8 FLOP/byte` vs. modern GPU ridge point `~150–400 FLOP/byte`). Reading compressed tiles (`1.3×–3×` smaller) from VRAM and decompressing them on-the-fly in **registers / shared memory** using idle Tensor Cores / ALUs **simultaneously shrinks VRAM footprint AND increases effective memory bandwidth (faster `tok/s`!)**.
2. **NO Train/Test Split Restriction — Minimize Strict Total MDL:**
   - Model weights are **static** and compressed offline once! You may aggressively specialize/overfit the decompressor per-model, per-layer, or per-tensor — **there is zero train/test leakage concern**.
   - **Strict MDL accounting (NON-NEGOTIABLE):** Every single bit required to reconstruct the exact original weights **bit-for-bit losslessly** MUST be counted in Total MDL:
     $$\text{Total MDL} = \text{Compressed Weight Bitstream} + \text{Decompressor Weights/Codebooks/LUTs} + \text{Tile Offsets/Metadata}$$
   - **100% Bit-Exact Round-Trip Verification:** Every compressor/decompressor must verify `reconstructed_bytes == original_bytes` (zero accuracy degradation!).
3. **Bigger Tiles Than CPU Cache Lines:** Unlike CPU L3 `64 B` lines, GPU GEMV weight tiles are **`2 KB – 64 KB`** (e.g. `128×128` BF16 = `32 KB` per CTA/warp tile!). That completely eliminates `tANS` state-flush tax (`< 0.005 bpb`) and unlocks **32-lane warp-parallel `tANS`**, **bitplane / exponent-mantissa splitting**, **2D spatial / low-rank / Tensor-Core-fused predictors**, and **hybrid per-tile selection**.

---

## 2. Existing Codebase Assets You Can Reuse Immediately

All located in `/home/matt/compression`:
- **Classical cache/float codecs (100% bit-exact C + Python):**
  - `cache_classical_codecs.c` (`libcache_classical.so`): `BDI`, `FPC`, `BPC`, `C-Pack`, `LZ4-Block`.
  - `bench_hycomp_and_fp.py`: `FP-XOR`, `EBPC` (16-bit zero-bitmap + BF16 high-byte delta), `HyComp`.
  - `bench_sc2_huffman.py`: `SC²` canonical Huffman (Byte & Word32).
- **Bit-exact parallel entropy coders:**
  - `cache_entropy_coders.c` (`libcache_entropy.so`): `Huff16-Top16` (12-bit canonical LUT) and `K`-lane multiplier-free bit-renorm `tANS` (`1/2/4/8`-lane; trivially generalizes to **32-lane warp-interleaved `tANS`** on GPU!).
- **Parallel zero-multiplier `W1.58 × A4` & ultra-fast neural predictors:**
  - `train_cache_neural.py` (`ParallelCacheNet`), `train_cache_phase2_and_nano.py` (`WireGatherNanoCacheNet`), `overnight_track1_nano4c.py` (`WireGatherNanoCacheNetV2` — `2`-hop wire-gather, `12` taps, `16b/32b/64b` stride-delta LUTs, `18`-way CopyGate).
- **Existing LLM weight data in workspace (plus feel free to pull a real open-weights LLM like Qwen2.5 / Llama-3 / SmolLM / DeepSeek-R1-Distill in BF16, FP8, INT8, Q4_K_M if not already cached!):**
  - `data/raw_bf16_weights.bin`, `data/cache_mem_traces/mem_bf16_act.bin`, `data/cache_mem_traces/mem_fp32_tensor.bin`, `data/real_mem_traces/heldout_eval__llm_bf16_infer_256B.bin`, `data/real_mem_traces/heldout_eval__llm_q4km_llamacpp_256B.bin`, `data/real_mem_traces/train__llm_fp32_infer_256B.bin`.

---

## 3. Recommended Research & Engineering Plan

### Track 1: Real LLM Weight & KV-Cache Benchmark Suite + Strict MDL Harness
- Collect real model weights across **4+ precisions**:
  1. **BF16 / FP16** (e.g., real Transformer linear layers: `q/k/v/o_proj`, `gate/up/down_proj`)
  2. **FP8 (E4M3)**
  3. **INT8 (per-channel quantized)**
  4. **INT4 / Q4_K_M / NF4** (already-quantized weights — test how much *extra* lossless compression is still left!)
  5. *(Optional bonus)* **KV-cache tensors** (BF16/FP8) during long-context decode.
- Build a unified bit-exact harness reporting:
  - **Payload `bpb`**, **Model/Table/Metadata overhead `bpb`**, **Strict Total MDL `bpb` & Effective Compression Ratio (`×`)**, **VRAM saved (GB)**, **Decompress FLOPs/byte & Shared-Mem footprint**, and **100% bit-exact verification**.

### Track 2: Strong Classical & Format-Aware GPU-Friendly Baselines
Benchmark head-to-head on identical weight tiles (`64 B`, `256 B`, `4 KB`, `32 KB`):
- Cache codecs from our repo: `BDI`, `BPC`, `EBPC`, `C-Pack`, `FP-XOR`, `SC²`, `HyComp-CPack-SC2`.
- Format-aware SOTA lossless weight codecs:
  - **Exponent-Mantissa / Bitplane Split + 32-lane `tANS` or Canonical Huffman** (DFloat11 / ZipNN style — in BF16 weights, the 8-bit exponent typically compresses from `8.0 -> ~2.6 bits`, giving **`~1.4–1.5×` lossless** with tiny table overhead and pure LUT decode!).
  - **Byte-shuffle / delta / XOR-transpose + `tANS` / `zstd -19` / `LZ4`**.

### Track 3: Lowest-MDL Overfit-Allowed Neural & Hybrid Decompressors (Within Idle GPU Compute!)
Push MDL as low as possible while keeping decode compute **strictly inside the GPU's idle decode budget** (`<= ~50–150 FLOP/byte`, Tensor-Core / warp-ALU friendly, zero serial bottleneck!):
1. **Per-Tensor / Per-Layer Overfit Parallel Predictors (`Nano4C-V2`, tiny 1–2 layer MLP/Conv2D, or Bitplane-Conditioned Predictor) + 32-lane `tANS`:**
   - Remember: a `100 KB` FP16/INT8 predictor amortized over a `100 MB` layer costs only **`0.008 bpb`** in MDL!
   - Predict mantissa/sign conditioned on decoded exponent + 2D neighbor weights (`W[r, c-1]`, `W[r-1, c]`), OR predict quantized weight blocks (`INT8`/`INT4`/`FP8`) in `2` or `4` parallel passes!
2. **Tensor-Core-Native Low-Rank / VQ-Residual + Lossless Entropy Coding (HUGE Potential!):**
   - Decompose weight matrix $W = U V^T + R$ (exact integer/BF16-rounded residual $R = W - \text{round}(UV^T)$).
   - Store $U, V$ (tiny) + `tANS`-compressed residual $R$! Because $R$ has dramatically lower variance / narrower exponent distribution than $W$, `tANS(R)` shrinks — AND during inference, $U V^T x$ runs natively on idle Tensor Cores while $R$ is decoded! Check strictly whether **Total MDL** (`bits(U) + bits(V) + bits(tANS(R))`) beats raw Bitplane-`tANS`!
3. **Structured Quantile / Per-Channel / Group-Conditioned `tANS` + `HyComp` Per-Tile Selector:**
   - Mix best-of-breed per tile (`min(Bitplane-tANS, Neural-tANS, LowRank-tANS, EBPC/C-Pack, Raw)`) — every selector bit counted in MDL!
4. **Hardware-Roofline Analysis:** Map every algorithm's `(Total MDL Ratio, Decode FLOPs/byte, SMEM/Reg pressure)` against the real GPU roofline (e.g., RTX 3080 Ti 12 GB: `912 GB/s`, `~34 TFLOPS FP32 / 136 TFLOPS FP16 TC` -> **ridge point ~150 FLOP/byte**; GB10 Blackwell; H100/B200)!

### Track 4: Real Fused GPU Decompression + GEMV Kernel (Triton / CUDA) & End-to-End Validation
- Build and benchmark a **real fused CUDA or Triton kernel** (start with your best-MDL GPU-friendly scheme: e.g., **Bitplane/Exponent 32-lane `tANS` or Canonical Huffman + Fused GEMV**, plus your best **Neural/Low-Rank Residual + `tANS` Fused GEMV**):
  - Measure real **VRAM footprint (MB/GB)** vs. uncompressed.
  - Measure real **effective bandwidth (`GB/s`)** and **decode latency (`ms/token` or `tok/s`)** at `batch = 1, 2, 4, 8` vs. `torch.matmul` (`cuBLAS`)!
  - Prove **bit-exact output match** (or exact bit-for-bit weight reconstruction) AND demonstrate fitting a model **larger than physical VRAM** (e.g. a `>12 GB` BF16 model inside `12 GB` RTX 3080 Ti VRAM, or equivalent scaled demo!) running at **`>= 1.0×` (or faster!)** decode speed!

---

## 4. Machine & Operational Rules

- **GPUs:** Check `nvidia-smi` before launching any GPU job!
  - **Local `NVIDIA GB10`** (Blackwell, unified memory, CUDA/Triton right here in `/home/matt/compression`): currently idle (check `nvidia-smi`; Pane `2.0` uses it when active).
  - **`windows-wsl` `RTX 3080 Ti (12 GB VRAM)`**: currently idle (check `nvidia-smi`; Pane `0.0` uses it when active). SSH pattern: `ssh -o BatchMode=yes -o RemoteCommand=none -o RequestTTY=no windows-wsl "wsl -d Ubuntu-24.04 -- bash -s" <<'EOF' ... EOF`.
  - **`legion-wsl` `RTX 3080 (10 GB VRAM)`**: currently **IN USE** by Pane `3.0` (`target-only HyComp-Full` run) — **do NOT use `legion-wsl` GPU** unless confirmed idle!
- **Python venv:** `/home/matt/compression/.venv/bin/python`.
- **Git & Public-Repo Hygiene:** Shared working tree on `main` (`mjtomei/compression`). NEVER run `git checkout <branch>`. Never commit `.pt`, `.log`, `.npz`, `.so`, large `.bin`, or personal paths/IPs.
- **Outputs:** Save structured JSON results under `/home/matt/compression/results/gpu_vram_compression_*.json` and keep replies concise & table-driven (Matt reads on glasses).
