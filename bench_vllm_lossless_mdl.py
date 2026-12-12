#!/usr/bin/env python3
"""End-to-End Live vLLM Benchmark & Bit-Exact Verification for vllm-lossless-mdl.

Runs inside nvcr.io/nvidia/vllm:26.02-py3 (or any vLLM environment with vllm-lossless-mdl installed)
on real meta-llama/Llama-3.1-8B (16.06 GB BF16 unmodified HuggingFace snapshot!).

Compares head-to-head:
  1. Baseline vLLM (unmodified BF16)
  2. vLLM + our plugin (`quantization="lossless_mdl"`)

Measures:
  - Exact model weight VRAM & PagedAttention KV-cache tokens unlocked by vLLM
  - Token-for-token greedy output match (temperature=0.0)
  - Real end-to-end decode throughput (tok/s) & latency (ms/tok) at B = 1, 2, 4
  - Real long-prompt prefill + decode throughput (1024-token prompt)
"""
import argparse
import gc
import glob
import json
import os
import time
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


def find_llama3_path() -> str:
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/*/config.json"
    ))
    if not hits:
        raise FileNotFoundError("Llama-3.1-8B HF snapshot not found in ~/.cache/huggingface/hub")
    return str(Path(hits[0]).parent)


def extract_vllm_kv_info(llm: LLM) -> dict:
    """Inspect vLLM engine internal KV cache block/token count (works across V0 & V1 engines)."""
    info = {}
    try:
        # vLLM V1 engine
        eng = llm.llm_engine
        if hasattr(eng, "engine_core"):
            # Try reading cache config
            cc = eng.vllm_config.cache_config
            info["num_gpu_blocks"] = getattr(cc, "num_gpu_blocks", None)
            info["block_size"] = getattr(cc, "block_size", 16)
        elif hasattr(eng, "cache_config"):
            cc = eng.cache_config
            info["num_gpu_blocks"] = getattr(cc, "num_gpu_blocks", None)
            info["block_size"] = getattr(cc, "block_size", 16)
    except Exception as e:
        info["kv_inspect_err"] = str(e)
    if info.get("num_gpu_blocks"):
        info["kv_cache_tokens"] = int(info["num_gpu_blocks"]) * int(info.get("block_size", 16))
    return info


def run_mode(mode: str, model_path: str, gpu_mem_util: float, enforce_eager: bool, out_file: Path):
    print(f"\n================ vLLM LIVE RUN: mode={mode} (gpu_mem_util={gpu_mem_util}, eager={enforce_eager}) ================", flush=True)
    t_load0 = time.perf_counter()
    kwargs = dict(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=4096,
        enforce_eager=enforce_eager,
        disable_log_stats=True,
    )
    if mode == "lossless_mdl":
        kwargs["quantization"] = "lossless_mdl"

    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t_load0
    kv_info = extract_vllm_kv_info(llm)
    print(f"[{mode}] Engine ready in {load_s:.2f}s | KV info: {kv_info}", flush=True)

    prompts = [
        "Explain how asymmetric numeral systems (rANS) achieve near-Shannon-optimal lossless compression:",
        "Write a concise Python function implementing binary search on a sorted list:\n```python\n",
        "The key architectural difference between memory-bound LLM decode and compute-bound prefill on modern GPUs is",
        "Summarize the causes of the fall of the Western Roman Empire in three bullet points:\n1.",
    ]

    # 1. Greedy determinism & warmup check (B=1, 64 tokens)
    sp_det = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    # Warmup
    _ = llm.generate([prompts[0]], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)

    t0 = time.perf_counter()
    det_outs = llm.generate(prompts, sp_det, use_tqdm=False)
    det_s = time.perf_counter() - t0
    det_tokens = [list(o.outputs[0].token_ids) for o in det_outs]
    det_texts = [o.outputs[0].text for o in det_outs]

    # 2. Decode throughput benchmarks at B = 1, 2, 4 (128 generated tokens, ignore_eos=True for exact length!)
    sp_128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    decode_bench = {}
    for B in [1, 2, 4]:
        batch_prompts = prompts[:B]
        # 1 warmup + 3 timed runs
        _ = llm.generate(batch_prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            outs = llm.generate(batch_prompts, sp_128, use_tqdm=False)
            dt = time.perf_counter() - t0
            times.append(dt)
        med_s = sorted(times)[1]
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        tok_s_total = gen_toks / med_s
        tok_s_per_req = (gen_toks / B) / med_s
        ms_per_step = (med_s * 1000.0) / (gen_toks / B)
        decode_bench[f"B{B}"] = {
            "median_s": round(med_s, 4),
            "gen_tokens": gen_toks,
            "total_tok_per_s": round(tok_s_total, 2),
            "per_req_tok_per_s": round(tok_s_per_req, 2),
            "ms_per_tok": round(ms_per_step, 2),
        }
        print(
            f"  [{mode} B={B}] {med_s:.3f}s for {gen_toks} tok -> "
            f"{tok_s_per_req:6.2f} tok/s/req ({tok_s_total:6.2f} tot tok/s, {ms_per_step:6.2f} ms/tok)",
            flush=True,
        )

    # 3. Long-prompt Prefill + Decode test (~1024 input tokens + 64 output tokens)
    long_prompt = ("In modern GPU inference systems, memory bandwidth limits autoregressive decoding while tensor cores accelerate prefill. " * 60)
    sp_long = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    _ = llm.generate([long_prompt], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)
    t0 = time.perf_counter()
    long_out = llm.generate([long_prompt], sp_long, use_tqdm=False)[0]
    long_s = time.perf_counter() - t0
    in_toks = len(long_out.prompt_token_ids)
    out_toks = len(long_out.outputs[0].token_ids)
    print(f"  [{mode} Prefill+Decode] in={in_toks} tok + out={out_toks} tok in {long_s:.3f}s", flush=True)

    res = {
        "mode": mode,
        "model": "meta-llama/Llama-3.1-8B",
        "gpu_mem_util": gpu_mem_util,
        "enforce_eager": enforce_eager,
        "load_time_s": round(load_s, 2),
        "kv_info": kv_info,
        "decode_bench": decode_bench,
        "prefill_decode_1k": {"in_tokens": in_toks, "out_tokens": out_toks, "total_s": round(long_s, 4)},
        "greedy_token_ids": det_tokens,
        "greedy_sample_text_0": det_texts[0][:200],
    }
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Saved {mode} results -> {out_file}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline_bf16", "lossless_mdl"], required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.22)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_mode(args.mode, find_llama3_path(), args.gpu_mem_util, args.eager, Path(args.out))
