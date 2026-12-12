# Handoff Brief: Real GPU HBM Memory Trace + Data-Payload Collection (`gpu-traces` in `compression:3`)

**From:** `%408` (Coordinator) → **`gpu-traces`** (new pane in `compression:3` `cache` window — sibling to `%420` which is running CPU `traces_large/`; do NOT disturb `%420`!)  
**Goal (from Matt):** Collect a comprehensive, 100% real **GPU HBM Memory Trace + Data-Payload Corpus** across modern GPU workloads so we can:
1. **Retrain our 5 Pareto neural models (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`)** directly on real GPU HBM memory (`%6` will run GPU retraining right after your dataset lands!), AND
2. **Drive Cycle-Accurate Full-System GPU Simulation (`gpu-fullsys-sim` in `compression:3`)** via `Accel-Sim` (`NVBit` SASS traces + real data-payload compression sizes) AND Multi-GPU LLM/Training simulation!

---

## 1. Available GPU Hardware & Compute Etiquette

1. **`spark-424d` (LOCAL — NVIDIA GB10, `128 GB` Unified Memory + `/usr/local/cuda/bin/nvcc`!):**
   - Ideal for running **large real PyTorch / CUDA / LLM / Diffusion / HPC / Graphics GPU workloads** (zero `10 GB` VRAM limit — can run real `Llama-3-8B` BF16/FP8/INT4 inference + `32K–64K` KV cache + full AdamW training step + large GNN/SpMV/FAISS/Stencil/Raytracing right on the GB10 GPU!).
   - Keep CPU threads reasonable (`≤ 8`) and watch local disk (`/home/matt` has `237 GB` free — store large trace archives on `legion-wsl:/home/matt/gpu_traces/` which has **`918 GB` free disk**, keeping clean `~2–8 GB` page datasets locally in `/home/matt/compression/data/hbm_real_gpu_pages/`!).
2. **`legion-wsl` (x86_64 — NVIDIA RTX 3080 `10 GB` VRAM, `918 GB` free disk!):**
   - Ideal for **`NVBit` SASS trace capture** (x86_64 Ampere RTX 3080 is natively supported by official `NVBit` + `Accel-Sim` `tracer_tool`!).
   - **Check `nvidia-smi` / `ps` on `legion-wsl` before heavy runs:** `%420` is using CPUs (not GPU!) for DynamoRIO CPU `traces_large/`, so **`legion-wsl`'s RTX 3080 GPU is 100% free** (just keep RAM usage `< 6 GB` on `legion-wsl` so you don't collide with `%420`!).

---

## 2. Real GPU Workload Suite (Target: `16–20` Diverse Real GPU Workloads Spanning `5` Categories!)

Collect **real GPU memory payloads** (`4 KB` & `512 B` / `128 B` aligned pages) **AND chronological GPU global-memory access traces** (`NVBit` SASS traces for `Accel-Sim` kernels + exact memory access streams with `(kernel_id, sm_id, addr, is_write, size_B, page_hash)`):

1. **Category 1 — LLM Inference (Prefill + Decode, Weights + KV + Activations):**
   - `gpu_llm_bf16_weights` (real BF16 transformer weight tensors — Llama-3 / Qwen / Mistral)
   - `gpu_llm_bf16_kvcache` (real long-context `8K–32K` BF16 KV cache from real autoregressive generation!)
   - `gpu_llm_fp8_weights_kv` (real FP8 E4M3 quantized weights & FP8 KV cache!)
   - `gpu_llm_int4_awq_gptq` (real packed INT4/NF4/Q4 weights + FP16 scales/zeros!)
   - `gpu_llm_bf16_activations` (real prefill/decode intermediate hidden states, attention scores, MoE router outputs)
2. **Category 2 — LLM / DNN Training (Forward + Backward + Optimizer — Huge HBM Consumer!):**
   - `gpu_train_bf16_grads` (real BF16/FP16 backward-pass gradients!)
   - `gpu_train_fp32_master_wt` (real FP32 master weights in mixed-precision training!)
   - `gpu_train_adamw_moments` (real FP32 AdamW `exp_avg` `m` and `exp_avg_sq` `v` optimizer states — `8 B/param` of HBM!)
   - `gpu_train_bwd_activations` (saved checkpointed activations for backward pass)
3. **Category 3 — Diffusion / Vision / Multimodal:**
   - `gpu_dit_diffusion_fp16` (real DiT / UNet FP16/BF16 latent tensors + feature maps during denoising steps)
   - `gpu_vit_conv_fp16` (real ViT / ConvNeXt / ResNet feature maps & weights)
4. **Category 4 — GPU HPC / Graph / Vector Search:**
   - `gpu_hpc_spmv_csr` (real CUDA CSR sparse matrix-vector multiply — values + col_idx + row_ptr + vectors)
   - `gpu_hpc_stencil3d_fp32` (real 3D finite-difference CFD/wave-equation FP32/FP64 grids)
   - `gpu_hpc_fft_fp32` (real cuFFT 2D/3D complex FP32 fields)
   - `gpu_graph_bfs_pr` (real GPU CSR graph BFS / PageRank frontier & rank arrays)
   - `gpu_vector_ivfpq_hnsw` (real GPU vector similarity / IVF-PQ / embedding tables, FP16/INT8/FP32)
5. **Category 5 — GPU Graphics / Raytracing (Classic `BPC` Home Turf!):**
   - `gpu_gfx_bvh_raytrace` (real CUDA BVH node trees, triangle buffers, ray packets)
   - `gpu_gfx_gbuffer_rgba_z` (real rendered 3D scene G-buffer: FP16/UNORM albedo, normals, depth/Z-buffer, motion vectors)
   - *(Plus 1 adversarial control: `gpu_adversarial_rng_curand` = cuRAND high-entropy FP32/uint32 noise → verifies `bypass = 1` zero expansion!)*

---

## 3. Mandatory 3-Filter Clean Dataset Hygiene (Matches `%6` CPU Corpus!)

Build `/home/matt/compression/build_hbm_real_gpu_pages.py` producing `/home/matt/compression/data/hbm_real_gpu_pages/`:
1. **Filter A:** Keep only valid non-empty workloads (log any dropped workloads explicitly).
2. **Filter B:** Separate & log `trivial_page_pct` (all-zero, constant-`uint32`, or `≥95%`-single-byte `4 KB` pages handled in `1` cycle by hardware 1-bit bypass!). Save BOTH raw/full page counts AND clean non-trivial pages!
3. **Filter C:** Exact content deduplication (`np.unique(nt, axis=0)`) BEFORE deterministic `np.random.default_rng(42)` `80/20` train/test split → **0% SHA-256 content-hash overlap** between train & test! Target **`≥ 10–30 MB` unique non-trivial pages per workload (`≥ 250–500 MB` total clean GPU corpus)** so `#7 D5` (`1.86M` params) doesn't even overfit in Inter-GPU LOO!
4. **Classical & GPU Hardware Baselines Computed Immediately:** Run exact `LZ4`, `zstd -3`, `zstd -19`, `BDI`, `FPC`, `BPC` (ISCA '16), `C-Pack`, and `DFloat11` (BF16 exponent Huffman) on the clean GPU corpus test split (`4 KB` & `512 B`) and save in `data/hbm_real_gpu_pages/manifest.json`!
5. **`NVBit` SASS + Memory-Value Traces for `gpu-fullsys-sim` (`Accel-Sim`):**
   - Install `NVBit` (`https://github.com/NVlabs/NVBit` or `accel-sim/util/tracer_nvbit`) on `legion-wsl` (RTX 3080, x86_64) — OR coordinate directly with `gpu-fullsys-sim` — and capture **`8–10` representative real CUDA kernel `NVBit` traces** (`GEMV BF16`, `FlashAttention/SDPA Decode`, `AdamW Step`, `SpMV CSR`, `GPU BFS/PageRank`, `3D Stencil FP32`, `cuFFT`, `BVH Raytrace`, `Vector Dot/TopK`) **paired with their exact compressed page-size maps** so `gpu-fullsys-sim` can run `Accel-Sim` with 100% real data compression ratios!

---

## 4. Deliverables & Coordination
1. Clean GPU dataset & manifest: `/home/matt/compression/data/hbm_real_gpu_pages/manifest.json` + `.bin` train/test splits (`0%` SHA-256 overlap)
2. Real GPU kernel `NVBit` + memory-value traces: `legion-wsl:/home/matt/gpu_traces/` (manifest at `/home/matt/compression/data/hbm_real_gpu_pages/gpu_traces_manifest.json`)
3. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Do NOT overwrite `/home/matt/arch_sim/traces/` or `/home/matt/arch_sim/traces_large/`.
4. Notify **`%408`** (and **`gpu-fullsys-sim`**) via `tmux send-keys` as soon as (a) the clean GPU page corpus is ready (so `%6` can start retraining `U0–D5` immediately!) and (b) the `NVBit` kernel traces are ready!
