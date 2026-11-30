#!/usr/bin/env python3
"""Offline LLM compression using Qwen3 + exact 32-bit/28-bit Arithmetic Coding.

Replicates the Offline Compression methodology of Ryan Greene's
"Compression and Intelligence" (following Deletang et al., 2023).
"""
import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOTAL_FREQ = 1 << 28  # 268,435,456

# Load C arithmetic coder shared library
_LIB_PATH = Path(__file__).resolve().parent / "libarith_coder.so"
_lib = ctypes.CDLL(str(_LIB_PATH))

_lib.ac_encode_intervals.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]
_lib.ac_encode_intervals.restype = ctypes.c_int

_lib.ac_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
_lib.ac_free.restype = None

_lib.ac_decoder_create.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_lib.ac_decoder_create.restype = ctypes.c_void_p

_lib.ac_decoder_destroy.argtypes = [ctypes.c_void_p]
_lib.ac_decoder_destroy.restype = None

_lib.ac_decoder_decode_from_cdf.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int32,
]
_lib.ac_decoder_decode_from_cdf.restype = ctypes.c_int32


def encode_intervals(lo_freqs: np.ndarray, hi_freqs: np.ndarray) -> bytes:
    lo_c = np.ascontiguousarray(lo_freqs, dtype=np.uint32)
    hi_c = np.ascontiguousarray(hi_freqs, dtype=np.uint32)
    assert lo_c.shape == hi_c.shape
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = _lib.ac_encode_intervals(
        lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(lo_c),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"ac_encode_intervals failed with code {rc}")
    try:
        return bytes(ctypes.string_at(out_ptr, out_len.value))
    finally:
        _lib.ac_free(out_ptr)


def build_full_cdf_from_logits_1d(logits_1d: torch.Tensor) -> np.ndarray:
    """Build exact monotonic uint32 CDF array of length V+1 from 1D logits."""
    V = logits_1d.shape[-1]
    rem = TOTAL_FREQ - V
    probs = torch.softmax(logits_1d.to(torch.float32), dim=-1)
    cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
    cum[-1] = 1.0
    cdf = np.empty(V + 1, dtype=np.uint32)
    cdf[0] = 0
    scaled = torch.floor(cum.to(torch.float64) * rem + 0.5).to(torch.int64).cpu().numpy()
    cdf[1:] = (np.arange(1, V + 1, dtype=np.int64) + scaled).astype(np.uint32)
    return cdf


def compute_intervals_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    micro_batch: int = 64,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact (lo_freq, hi_freq) intervals and Shannon bits for a chunk of logits.

    Matches build_full_cdf_from_logits_1d identically using float32 softmax + float32 cumsum.
    """
    T, V = logits.shape
    rem = TOTAL_FREQ - V
    lo_all = np.empty(T, dtype=np.uint32)
    hi_all = np.empty(T, dtype=np.uint32)
    total_bits = 0.0

    for start in range(0, T, micro_batch):
        end = min(start + micro_batch, T)
        z = logits[start:end].to(torch.float32)
        tgt = targets[start:end]
        probs = torch.softmax(z, dim=-1)
        row_idx = torch.arange(end - start, device=z.device)
        p_tgt = probs[row_idx, tgt].clamp_min(1e-38)
        total_bits += float((-torch.log2(p_tgt)).sum().item())

        cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
        cum[:, -1] = 1.0

        hi_cum = cum[row_idx, tgt]
        tgt_minus_1 = (tgt - 1).clamp_min(0)
        lo_cum = cum[row_idx, tgt_minus_1]

        lo_f = torch.where(
            tgt == 0,
            torch.zeros_like(tgt),
            tgt + torch.floor(lo_cum.to(torch.float64) * rem + 0.5).to(torch.int64),
        )
        hi_f = (tgt + 1) + torch.floor(hi_cum.to(torch.float64) * rem + 0.5).to(torch.int64)

        lo_all[start:end] = lo_f.cpu().numpy().astype(np.uint32)
        hi_all[start:end] = hi_f.cpu().numpy().astype(np.uint32)

    return lo_all, hi_all, total_bits


def unit_test_arith_coder():
    rng = np.random.default_rng(42)
    V = 151936
    N = 100
    # Zipf-like logits
    logits = torch.from_numpy(rng.normal(0.0, 2.5, size=(N, V)))
    probs = torch.softmax(logits, dim=-1)
    syms = torch.multinomial(probs, num_samples=1).squeeze(-1)

    lo_f, hi_f, shannon_bits = compute_intervals_from_logits(logits, syms, micro_batch=50)
    compressed = encode_intervals(lo_f, hi_f)

    # Decode step by step
    buf = (ctypes.c_uint8 * len(compressed)).from_buffer_copy(compressed)
    dec = _lib.ac_decoder_create(buf, len(compressed))
    decoded = []
    try:
        for i in range(N):
            cdf = build_full_cdf_from_logits_1d(logits[i])
            s = _lib.ac_decoder_decode_from_cdf(
                dec, cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), V
            )
            decoded.append(s)
    finally:
        _lib.ac_decoder_destroy(dec)

    assert decoded == syms.tolist(), "Arithmetic coder round-trip MISMATCH!"
    ac_bits = len(compressed) * 8
    print(
        f"[OK] Arithmetic coder unit test passed (N={N}, V={V}): "
        f"Shannon={shannon_bits:.2f} bits, AC={ac_bits} bits (overhead={ac_bits - shannon_bits:.2f} bits)"
    )


def verify_autoregressive_roundtrip(
    model,
    tokenizer,
    text: str,
    bos_id: int,
    max_tokens: int = 128,
    dtype_label: str = "bf16",
):
    """True end-to-end lossless test: encode with parallel prefill, then decode
    autoregressively from ONLY the compressed bitstream + model weights.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
    orig_text = tokenizer.decode(ids, skip_special_tokens=False)

    # 1. Encode via single prefill forward pass
    inp = torch.tensor([[bos_id] + ids[:-1]], dtype=torch.long, device=model.device)
    tgt = torch.tensor(ids, dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = model(inp).logits[0]  # [T, V]
    lo_f, hi_f, shannon_bits = compute_intervals_from_logits(logits, tgt)
    compressed = encode_intervals(lo_f, hi_f)

    # 2. Decode autoregressively using KV cache
    buf = (ctypes.c_uint8 * len(compressed)).from_buffer_copy(compressed)
    dec = _lib.ac_decoder_create(buf, len(compressed))
    decoded_kv = []
    past = None
    cur_tok = torch.tensor([[bos_id]], dtype=torch.long, device=model.device)
    try:
        with torch.inference_mode():
            for _ in range(len(ids)):
                out = model(cur_tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                step_logits = out.logits[0, -1]
                cdf = build_full_cdf_from_logits_1d(step_logits)
                sym = _lib.ac_decoder_decode_from_cdf(
                    dec, cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), step_logits.shape[-1]
                )
                decoded_kv.append(sym)
                cur_tok = torch.tensor([[sym]], dtype=torch.long, device=model.device)
    finally:
        _lib.ac_decoder_destroy(dec)

    exact_kv = decoded_kv == ids
    first_diff_kv = next((i for i, (a, b) in enumerate(zip(ids, decoded_kv)) if a != b), None)

    # 3. Also test non-cached full-prefix autoregressive decode (for diagnostics if KV differs)
    exact_nocache = None
    if not exact_kv:
        dec2 = _lib.ac_decoder_create(buf, len(compressed))
        decoded_nc = []
        prefix = [bos_id]
        try:
            with torch.inference_mode():
                for _ in range(len(ids)):
                    out = model(torch.tensor([prefix], dtype=torch.long, device=model.device), use_cache=False)
                    step_logits = out.logits[0, -1]
                    cdf = build_full_cdf_from_logits_1d(step_logits)
                    sym = _lib.ac_decoder_decode_from_cdf(
                        dec2, cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), step_logits.shape[-1]
                    )
                    decoded_nc.append(sym)
                    prefix.append(sym)
        finally:
            _lib.ac_decoder_destroy(dec2)
        exact_nocache = decoded_nc == ids

    return {
        "dtype": dtype_label,
        "num_tokens": len(ids),
        "raw_bytes": len(orig_text.encode("utf-8")),
        "compressed_bytes": len(compressed),
        "shannon_bits": shannon_bits,
        "ac_bits": len(compressed) * 8,
        "exact_kv_roundtrip": exact_kv,
        "first_diff_kv": first_diff_kv,
        "exact_nocache_roundtrip": exact_nocache,
    }


def compress_file_with_model(
    model,
    tokenizer,
    path: Path,
    context_len: int = 2048,
    stride: int = 2048,
    bos_id: int = 151643,
):
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8")
    # Tokenize without letting special-token strings be eaten if any exist; verify exact byte round-trip
    ids = tokenizer.encode(text, add_special_tokens=False)
    decoded_bytes = tokenizer.decode(ids, skip_special_tokens=False).encode("utf-8")
    exact_tok_roundtrip = decoded_bytes == raw_bytes
    if not exact_tok_roundtrip:
        # Fallback: try encoding with split_special_tokens if supported
        try:
            ids_alt = tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
            if tokenizer.decode(ids_alt, skip_special_tokens=False).encode("utf-8") == raw_bytes:
                ids = ids_alt
                exact_tok_roundtrip = True
        except Exception:
            pass

    n_tok = len(ids)
    lo_parts = []
    hi_parts = []
    total_shannon_bits = 0.0

    t0 = time.perf_counter()
    pos = 0
    chunks = 0
    while pos < n_tok:
        if pos == 0 or stride >= context_len:
            # Non-overlapping chunk: prepend BOS so token `pos` is predicted
            chunk_targets = ids[pos : min(pos + context_len, n_tok)]
            inp_ids = [bos_id] + chunk_targets[:-1]
            eval_start = 0
            step = len(chunk_targets)
        else:
            # Sliding window: keep (context_len - stride) prior tokens as context
            ctx_prefix = context_len - stride
            win_start = max(0, pos - ctx_prefix)
            win_end = min(pos + stride, n_tok)
            inp_ids = ids[win_start : win_end - 1]
            # Wait: we want to predict ids[pos:win_end], each conditioned on its predecessors
            # Input at index j predicts ids[win_start + j + 1].
            # So to predict ids[pos], we need input up to win_end - 1, and slice from (pos - win_start - 1)
            # If win_start == pos (shouldn't happen here since pos > 0 and ctx_prefix > 0), prepend BOS.
            eval_start = pos - win_start - 1
            chunk_targets = ids[pos:win_end]
            step = len(chunk_targets)

        inp = torch.tensor([inp_ids], dtype=torch.long, device=model.device)
        tgt = torch.tensor(chunk_targets, dtype=torch.long, device=model.device)
        with torch.inference_mode():
            logits = model(inp, use_cache=False).logits[0, eval_start:]
        assert logits.shape[0] == tgt.shape[0], f"{logits.shape} vs {tgt.shape}"

        lo_c, hi_c, bits_c = compute_intervals_from_logits(logits, tgt)
        lo_parts.append(lo_c)
        hi_parts.append(hi_c)
        total_shannon_bits += bits_c

        pos += step
        chunks += 1

    lo_all = np.concatenate(lo_parts)
    hi_all = np.concatenate(hi_parts)
    compressed = encode_intervals(lo_all, hi_all)
    elapsed = time.perf_counter() - t0

    raw_len = len(raw_bytes)
    ac_bytes = len(compressed)
    # Also add small 8-byte header (uint64 token count) for self-delimiting bitstream
    header_bytes = 8
    total_stream_bytes = ac_bytes + header_bytes
    return {
        "raw_bytes": raw_len,
        "num_tokens": n_tok,
        "bytes_per_token": raw_len / max(1, n_tok),
        "exact_tokenizer_roundtrip": exact_tok_roundtrip,
        "chunks": chunks,
        "context_len": context_len,
        "stride": stride,
        "shannon_bits": total_shannon_bits,
        "shannon_bpb": total_shannon_bits / raw_len,
        "ac_bytes": ac_bytes,
        "total_stream_bytes": total_stream_bytes,
        "ac_bpb": (total_stream_bytes * 8.0) / raw_len,
        "ac_overhead_bpb": ((total_stream_bytes * 8.0) - total_shannon_bits) / raw_len,
        "elapsed_sec": elapsed,
        "tokens_per_sec": n_tok / max(1e-6, elapsed),
        "kb_per_sec": (raw_len / 1024.0) / max(1e-6, elapsed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run unit test only")
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"])
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.20, help="Hard PyTorch CUDA memory cap fraction (default 0.20 ~ 24 GiB on 119 GiB GB10)")
    parser.add_argument("--verify-decode", action="store_true")
    parser.add_argument("--out", default="/home/matt/compression/results/llm_results.json")
    args = parser.parse_args()

    if torch.cuda.is_available() and args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
        print(f"[MemCap] PyTorch per-process GPU memory fraction set to {args.gpu_mem_fraction:.2f}", flush=True)

    unit_test_arith_coder()
    if args.test:
        return

    baselines_path = Path("/home/matt/compression/results/datasets_and_baselines.json")
    datasets_meta = json.loads(baselines_path.read_text())
    ds_names = args.datasets if args.datasets else list(datasets_meta.keys())

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    out_path = Path(args.out)
    if out_path.exists():
        all_results = json.loads(out_path.read_text())
    else:
        all_results = {"runs": {}, "decode_verifications": []}

    for model_id in args.models:
        print(f"\n=== Loading {model_id} ({args.dtype}) ===", flush=True)
        t_load = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            device_map="cuda",
        )
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        # Prefer <|endoftext|> (151643) as chunk-start BOS for Qwen3
        eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(eot_id, int) and eot_id >= 0:
            bos_id = eot_id
        else:
            bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        print(
            f"Loaded {model_id} ({n_params/1e9:.3f}B params, bos_id={bos_id}) in {time.perf_counter()-t_load:.1f}s",
            flush=True,
        )

        if args.verify_decode:
            sample_text = Path(datasets_meta["claude_transcript"]["path"]).read_text()[:4000]
            v = verify_autoregressive_roundtrip(model, tokenizer, sample_text, bos_id, max_tokens=128, dtype_label=args.dtype)
            v["model_id"] = model_id
            print(f"[Decode Verify] {v}", flush=True)
            all_results["decode_verifications"].append(v)

        run_key = f"{model_id}|ctx={args.context_len}|stride={args.stride}|{args.dtype}"
        all_results["runs"].setdefault(run_key, {"model_id": model_id, "n_params": n_params, "datasets": {}})

        for ds in ds_names:
            meta = datasets_meta[ds]
            res = compress_file_with_model(
                model,
                tokenizer,
                Path(meta["path"]),
                context_len=args.context_len,
                stride=args.stride,
                bos_id=bos_id,
            )
            all_results["runs"][run_key]["datasets"][ds] = res
            print(
                f"  {ds:<22} | ac_bpb={res['ac_bpb']:.4f} (shannon={res['shannon_bpb']:.4f}, "
                f"zstd={meta['zstd_19_bpb']:.4f}) | tok_rt={res['exact_tokenizer_roundtrip']} | "
                f"{res['tokens_per_sec']:.0f} tok/s ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )
            out_path.write_text(json.dumps(all_results, indent=2))

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
