#!/usr/bin/env python3
"""Full-block single-window (up to 128 KB / 32K tokens) and bigger-model scaling
benchmark using sliced lm_head projection to keep peak VRAM low.
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from block_benchmark import split_utf8_blocks
from llm_compress import compute_intervals_from_logits, encode_intervals

RESULTS_DIR = Path("/home/matt/compression/results")


def score_sequence_sliced_lm_head(
    model,
    ids: list[int],
    bos_id: int,
    max_ctx: int = 32768,
    lm_head_chunk: int = 512,
):
    """Exact offline compression using sliced lm_head so peak logits VRAM stays ~150 MB
    even for 32K-token single-window blocks.
    """
    n_tok = len(ids)
    lo_parts = []
    hi_parts = []
    total_shannon_bits = 0.0
    pos = 0
    windows = 0

    while pos < n_tok:
        sub = ids[pos : min(pos + max_ctx, n_tok)]
        inp = torch.tensor([[bos_id] + sub[:-1]], dtype=torch.long, device=model.device)
        tgt = torch.tensor(sub, dtype=torch.long, device=model.device)
        with torch.inference_mode():
            hidden = model.model(inp, use_cache=False).last_hidden_state[0]  # [T, d]
            T = hidden.shape[0]
            for s in range(0, T, lm_head_chunk):
                e = min(s + lm_head_chunk, T)
                logits_slice = model.lm_head(hidden[s:e])  # [slice, V]
                lo_c, hi_c, bits_c = compute_intervals_from_logits(
                    logits_slice, tgt[s:e], micro_batch=64
                )
                lo_parts.append(lo_c)
                hi_parts.append(hi_c)
                total_shannon_bits += bits_c
                del logits_slice
            del hidden, inp, tgt
        pos += len(sub)
        windows += 1

    comp = encode_intervals(np.concatenate(lo_parts), np.concatenate(hi_parts))
    return comp, total_shannon_bits, windows


def eval_blocks_single_window(
    model,
    tokenizer,
    bos_id: int,
    raw: bytes,
    block_size: int,
    max_ctx: int = 32768,
):
    blocks = split_utf8_blocks(raw, block_size) if block_size < len(raw) else [raw]
    total_ac = 0
    total_hdr = 0
    total_bits = 0.0
    total_toks = 0
    max_block_toks = 0
    total_windows = 0
    t0 = time.perf_counter()

    for blk in blocks:
        ids = tokenizer.encode(blk.decode("utf-8", errors="replace"), add_special_tokens=False)
        if not ids:
            continue
        total_toks += len(ids)
        max_block_toks = max(max_block_toks, len(ids))
        comp, bits, wins = score_sequence_sliced_lm_head(model, ids, bos_id, max_ctx=max_ctx)
        total_ac += len(comp)
        total_hdr += 4
        total_bits += bits
        total_windows += wins

    dt = time.perf_counter() - t0
    raw_len = len(raw)
    total_bytes = total_ac + total_hdr
    return {
        "block_size": block_size,
        "num_blocks": len(blocks),
        "total_tokens": total_toks,
        "max_block_tokens": max_block_toks,
        "total_windows": total_windows,
        "max_ctx": max_ctx,
        "ac_bytes": total_ac,
        "header_bytes": total_hdr,
        "total_bytes": total_bytes,
        "ac_bpb": (total_bytes * 8.0) / raw_len,
        "shannon_bpb": total_bits / raw_len,
        "elapsed_sec": dt,
        "encode_kb_per_sec": (raw_len / 1024.0) / max(1e-6, dt),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full_blocks", "model_scale"], required=True)
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B-Base"])
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.18)
    parser.add_argument("--out", default=str(RESULTS_DIR / "full_block_and_scale.json"))
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    print(f"[MemCap] GPU fraction={args.gpu_mem_fraction:.2f}", flush=True)

    datasets_meta = json.loads((RESULTS_DIR / "datasets_and_baselines.json").read_text())
    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {"full_blocks": {}, "model_scale": {}}

    if args.mode == "full_blocks":
        # Test true single-window full blocks at 32KB, 64KB, 128KB (max_ctx=32768)
        # vs classical zstd-19 at 128KB on the same 512KB slices
        ds_list = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl"]
        block_sizes = [32768, 65536, 131072]

        # Compute classical zstd-19 / gzip-9 for 128KB too
        results.setdefault("classical_128kb", {})
        for ds in ds_list:
            raw = Path(datasets_meta[ds]["path"]).read_bytes()[:524288]
            while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
                raw = raw[:-1]
            blocks = split_utf8_blocks(raw, 131072)
            gz = sum(len(subprocess.check_output(["gzip", "-9", "-c"], input=b)) for b in blocks)
            zs = sum(len(subprocess.check_output(["zstd", "-19", "-c", "-q"], input=b)) for b in blocks)
            d_path = Path("/home/matt/compression/data/zstd_dicts") / (
                {"claude_raw_jsonl": "claude_raw.dict", "claude_transcript": "claude_transcript.dict", "agy_raw_jsonl": "agy_raw.dict"}[ds]
            )
            zd = sum(len(subprocess.check_output(["zstd", "-19", "-D", str(d_path), "-c", "-q"], input=b)) for b in blocks) if d_path.exists() else None
            results["classical_128kb"][ds] = {
                "raw_bytes": len(raw),
                "gzip_9_bpb": gz * 8.0 / len(raw),
                "zstd_19_bpb": zs * 8.0 / len(raw),
                "zstd_19_dict_bpb": (zd * 8.0 / len(raw)) if zd else None,
            }

        for model_id in args.models:
            print(f"\n=== Full-Block Single-Window Test: {model_id} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
            model.eval()
            bos_id = tok.convert_tokens_to_ids("<|endoftext|>")
            results["full_blocks"].setdefault(model_id, {})

            for ds in ds_list:
                raw = Path(datasets_meta[ds]["path"]).read_bytes()[:524288]
                while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
                    raw = raw[:-1]
                results["full_blocks"][model_id].setdefault(ds, {})
                for bsz in block_sizes:
                    lbl = f"{bsz // 1024}KB_fullwin"
                    res = eval_blocks_single_window(model, tok, bos_id, raw, bsz, max_ctx=32768)
                    results["full_blocks"][model_id][ds][lbl] = res
                    print(
                        f"  {ds:<20} {lbl:<14} | bpb={res['ac_bpb']:.4f} | "
                        f"max_tok={res['max_block_tokens']} wins={res['total_windows']}/{res['num_blocks']} | "
                        f"{res['encode_kb_per_sec']:.1f} KB/s ({res['elapsed_sec']:.1f}s)",
                        flush=True,
                    )
                    out_path.write_text(json.dumps(results, indent=2))
            del model
            gc.collect()
            torch.cuda.empty_cache()

    elif args.mode == "model_scale":
        # Bigger model scaling (1.7B-Base, 8B-Base) on 256KB slices (fast & apples-to-apples)
        # across 4 core datasets at both ctx=2048 (matching paper replication) and 4KB / 16KB blocks
        ds_list = ["magnifica_humanitas", "claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl"]
        max_bytes = 262144  # 256 KB (matches paper's 239 KB Magnifica scale; 64x 4KB blocks)

        # Record exact classical baselines on the exact same 256KB slice
        results.setdefault("scale_256kb_classical", {})
        for ds in ds_list:
            raw = Path(datasets_meta[ds]["path"]).read_bytes()[:max_bytes]
            while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
                raw = raw[:-1]
            c_entry = {"raw_bytes": len(raw)}
            for bsz, lbl in [(4096, "4KB"), (16384, "16KB"), (len(raw), "full")]:
                blks = split_utf8_blocks(raw, bsz) if bsz < len(raw) else [raw]
                gz = sum(len(subprocess.check_output(["gzip", "-9", "-c"], input=b)) for b in blks)
                zs = sum(len(subprocess.check_output(["zstd", "-19", "-c", "-q"], input=b)) for b in blks)
                c_entry[lbl] = {"gzip_9_bpb": gz * 8.0 / len(raw), "zstd_19_bpb": zs * 8.0 / len(raw)}
            results["scale_256kb_classical"][ds] = c_entry

        for model_id in args.models:
            print(f"\n=== Model Scaling Test: {model_id} ===", flush=True)
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())
            bos_id = tok.convert_tokens_to_ids("<|endoftext|>")
            print(f"Loaded {model_id} ({n_params/1e9:.3f}B params) in {time.perf_counter()-t0:.1f}s", flush=True)

            results["model_scale"].setdefault(model_id, {"n_params": n_params, "datasets": {}})
            for ds in ds_list:
                raw = Path(datasets_meta[ds]["path"]).read_bytes()[:max_bytes]
                while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
                    raw = raw[:-1]
                results["model_scale"][model_id]["datasets"].setdefault(ds, {})
                for bsz, max_ctx, lbl in [(4096, 8192, "4KB"), (16384, 8192, "16KB"), (len(raw), 2048, "ctx2048")]:
                    res = eval_blocks_single_window(model, tok, bos_id, raw, bsz, max_ctx=max_ctx)
                    results["model_scale"][model_id]["datasets"][ds][lbl] = res
                    print(
                        f"  {ds:<20} {lbl:<8} | bpb={res['ac_bpb']:.4f} | "
                        f"{res['encode_kb_per_sec']:.1f} KB/s ({res['elapsed_sec']:.1f}s)",
                        flush=True,
                    )
                    out_path.write_text(json.dumps(results, indent=2))
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
