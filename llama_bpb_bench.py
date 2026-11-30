#!/usr/bin/env python3
"""Evaluate GGUF models (Qwen3.5-0.8B-Base, Qwen3.5-9B-Base) using local CUDA
llama-perplexity and convert exact NLL to bits-per-byte (bpb).

Note: llama-perplexity evaluates the second half of each `-c ctx` chunk
(tokens [ctx/2, ctx) conditioned on [0, ctx/2)), giving mean NLL = ln(PPL) nats/token.
Exact tokens_per_byte is computed via the matching HF tokenizer and cross-checked
against llama-perplexity's reported chunk count (floor(total_tokens / ctx)).
"""
import argparse
import json
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path

from transformers import AutoTokenizer

LLAMA_PPL = "/home/matt/llama.cpp/build-master/bin/llama-perplexity"
RESULTS_DIR = Path("/home/matt/compression/results")


def run_llama_ppl_bpb(model_path: str, tokenizer, text_path: Path, ctx: int = 2048, max_bytes: int = 262144, ngl: int = 99):
    raw = text_path.read_bytes()[:max_bytes]
    while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
        raw = raw[:-1]
    raw_len = len(raw)
    text = raw.decode("utf-8", errors="replace")
    hf_tokens = len(tokenizer.encode(text, add_special_tokens=False))

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        tf.write(raw)
        tmp_path = Path(tf.name)

    try:
        cmd = [
            LLAMA_PPL,
            "-m", model_path,
            "-f", str(tmp_path),
            "-c", str(ctx),
            "-ngl", str(ngl),
            "-fa", "on",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed = time.perf_counter() - t0
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            return {"error": combined[-1500:], "returncode": proc.returncode}

        m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
        m_chunks = re.search(r"calculating perplexity over\s+(\d+)\s+chunks", combined)
        ppl = float(m_ppl.group(1)) if m_ppl else None
        ppl_se = float(m_ppl.group(2)) if m_ppl else None
        n_chunks = int(m_chunks.group(1)) if m_chunks else None

        # Cross-check token count: llama.cpp adds 1 BOS or matches HF tokenizer closely
        bpb = (math.log(ppl) / math.log(2.0)) * (hf_tokens / raw_len) if ppl else None
        # Also compute conservative upper-bound bpb if llama tokens == (n_chunks + 1) * ctx - 1
        return {
            "raw_bytes": raw_len,
            "ctx": ctx,
            "hf_tokens": hf_tokens,
            "n_chunks": n_chunks,
            "expected_chunks": hf_tokens // ctx,
            "bytes_per_token": raw_len / max(1, hf_tokens),
            "ppl": ppl,
            "ppl_se": ppl_se,
            "bpb": bpb,
            "elapsed_sec": elapsed,
            "kb_per_sec": (raw_len / 1024.0) / max(1e-6, elapsed),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-id", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["magnifica_humanitas", "claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code"],
    )
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-bytes", type=int, default=262144)
    parser.add_argument("--out", default=str(RESULTS_DIR / "llama_ppl_results.json"))
    args = parser.parse_args()

    ds_paths = {
        "magnifica_humanitas": "/home/matt/compression/data/magnifica_humanitas.txt",
        "claude_raw_jsonl": "/home/matt/compression/data/claude_raw.jsonl",
        "claude_transcript": "/home/matt/compression/data/claude_transcript.txt",
        "agy_raw_jsonl": "/home/matt/compression/data/agy_raw.jsonl",
        "source_code": "/home/matt/compression/data/source_code.txt",
    }

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id)
    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    results.setdefault(args.label, {"model_path": args.model_path, "ctx": args.ctx, "datasets": {}})

    print(f"\n=== llama-perplexity: {args.label} (ctx={args.ctx}, max_bytes={args.max_bytes}) ===", flush=True)
    for ds in args.datasets:
        p = Path(ds_paths[ds])
        res = run_llama_ppl_bpb(args.model_path, tokenizer, p, ctx=args.ctx, max_bytes=args.max_bytes)
        results[args.label]["datasets"][ds] = res
        out_path.write_text(json.dumps(results, indent=2))
        if "error" in res:
            print(f"  {ds:<22} ERROR: {res['error'][-300:]}", flush=True)
        else:
            print(
                f"  {ds:<22} | bpb={res['bpb']:.4f} (PPL={res['ppl']:.3f} +/- {res['ppl_se']:.3f}) | "
                f"toks={res['hf_tokens']} chunks={res['n_chunks']}/{res['expected_chunks']} | "
                f"{res['kb_per_sec']:.1f} KB/s ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
