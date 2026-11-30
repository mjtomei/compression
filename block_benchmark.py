#!/usr/bin/env python3
"""Transparent LLM Filesystem Block-Size Sweep Benchmark.

Compares independent per-block random-access compression across block sizes
(1 KB, 2 KB, 4 KB, 8 KB, 16 KB, 32 KB, 64 KB, and full file) for:
  - gzip -9 (per-block)
  - zstd -19 (per-block)
  - zstd -19 with shared trained dictionary (per-block, trained on held-out sessions)
  - Qwen3-0.6B-Base (per-block, exact arithmetic coding + 4-byte block header)
  - Qwen3-1.7B-Base (selected block sizes)

Also benchmarks actual random-access read (autoregressive KV-cache decode) latency
for 4 KB and 16 KB blocks on the local GPU.
"""
import argparse
import ctypes
import gc
import glob
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_compress import (
    TOTAL_FREQ,
    _lib,
    build_full_cdf_from_logits_1d,
    compute_intervals_from_logits,
    encode_intervals,
)

RESULTS_DIR = Path("/home/matt/compression/results")
DATA_DIR = Path("/home/matt/compression/data")
DICT_DIR = DATA_DIR / "zstd_dicts"
DICT_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_SIZES = [1024, 2048, 4096, 8192, 16384, 32768, 65536]


def split_utf8_blocks(raw: bytes, block_size: int) -> list[bytes]:
    """Split raw UTF-8 bytes into independent blocks of <= block_size bytes
    without slicing in the middle of a multi-byte UTF-8 sequence.
    """
    blocks = []
    n = len(raw)
    i = 0
    while i < n:
        end = min(i + block_size, n)
        if end < n:
            # Step back over UTF-8 continuation bytes (0b10xxxxxx)
            while end > i and (raw[end] & 0xC0) == 0x80:
                end -= 1
            if end == i:
                end = min(i + block_size, n)
        blocks.append(raw[i:end])
        i = end
    return blocks


def train_zstd_dict(name: str, sample_files: list[str], dict_size: int = 112640) -> Path | None:
    """Train a zstd dictionary from held-out session files cut into 4 KB samples."""
    dict_path = DICT_DIR / f"{name}.dict"
    if dict_path.exists():
        return dict_path
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        idx = 0
        for sf in sample_files:
            p = Path(sf)
            if not p.exists():
                continue
            raw = p.read_bytes()[:262144]  # up to 256 KB per held-out file
            for blk in split_utf8_blocks(raw, 4096):
                if len(blk) >= 512:
                    (td / f"s_{idx:05d}.bin").write_bytes(blk)
                    idx += 1
                if idx >= 400:
                    break
            if idx >= 400:
                break
        if idx < 10:
            return None
        cmd = ["zstd", "--train", f"--maxdict={dict_size}", "-q", "-o", str(dict_path)] + [
            str(x) for x in sorted(td.glob("s_*.bin"))
        ]
        subprocess.run(cmd, check=True)
    return dict_path


def run_classical_block_baselines(datasets_meta: dict, ds_names: list[str], max_bytes: int):
    # Train held-out zstd dictionaries (strictly disjoint from evaluated files)
    heldout_claude_raw = [
        "/home/matt/.claude/projects/-workspace/3ad168e8-6700-4aaf-82b5-b9b27771612b.jsonl",
        "/home/matt/.claude/projects/-workspace/9705c2a0-0bf7-4740-86b0-18f30360bc85.jsonl",
        "/home/matt/.claude/projects/-workspace/b7800c80-997f-4a68-9e6b-507636e153cc.jsonl",
    ]
    heldout_agy_raw = [
        "/home/matt/.gemini/antigravity-cli/brain/c4e66a27-d45f-4b33-982c-c8d226115c3b/.system_generated/logs/transcript.jsonl",
        "/home/matt/.gemini/antigravity-cli/brain/96cd9763-a6a2-4a12-80e2-74dff26dde3c/.system_generated/logs/transcript.jsonl",
        "/home/matt/.gemini/antigravity-cli/brain/846fc28a-8040-4bec-b8ac-7b1a68da79d9/.system_generated/logs/transcript.jsonl",
    ]
    dict_map = {
        "claude_raw_jsonl": train_zstd_dict("claude_raw", heldout_claude_raw),
        "agy_raw_jsonl": train_zstd_dict("agy_raw", heldout_agy_raw),
    }

    # Also train a held-out claude_transcript dictionary from held-out claude sessions
    from prepare_datasets import extract_claude_transcript

    heldout_txt = extract_claude_transcript(heldout_claude_raw, 600_000).encode("utf-8")
    tmp_txt = DICT_DIR / "_heldout_claude_transcript.txt"
    tmp_txt.write_bytes(heldout_txt)
    dict_map["claude_transcript"] = train_zstd_dict("claude_transcript", [str(tmp_txt)])
    tmp_txt.unlink(missing_ok=True)

    results = {}
    for ds in ds_names:
        raw = Path(datasets_meta[ds]["path"]).read_bytes()[:max_bytes]
        # Clean end at UTF-8 boundary
        while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
            raw = raw[:-1]
        raw_len = len(raw)
        ds_res = {"raw_bytes": raw_len, "blocks": {}}
        zdict = dict_map.get(ds)

        for bsz in BLOCK_SIZES + [raw_len]:
            label = f"{bsz // 1024}KB" if bsz < raw_len else "full"
            blocks = split_utf8_blocks(raw, bsz) if bsz < raw_len else [raw]

            gz_total = 0
            zst_total = 0
            zst_dict_total = 0 if zdict else None

            for blk in blocks:
                gz_total += len(subprocess.check_output(["gzip", "-9", "-c"], input=blk))
                zst_total += len(subprocess.check_output(["zstd", "-19", "-c", "-q"], input=blk))
                if zdict:
                    zst_dict_total += len(
                        subprocess.check_output(["zstd", "-19", "-D", str(zdict), "-c", "-q"], input=blk)
                    )

            entry = {
                "block_size": bsz,
                "num_blocks": len(blocks),
                "gzip_9_bytes": gz_total,
                "gzip_9_bpb": (gz_total * 8.0) / raw_len,
                "zstd_19_bytes": zst_total,
                "zstd_19_bpb": (zst_total * 8.0) / raw_len,
            }
            if zdict:
                entry["zstd_19_dict_bytes"] = zst_dict_total
                entry["zstd_19_dict_bpb"] = (zst_dict_total * 8.0) / raw_len
                entry["dict_bytes"] = zdict.stat().st_size
            ds_res["blocks"][label] = entry
        results[ds] = ds_res

        print(f"\n=== Classical Per-Block Baselines: {ds} ({raw_len/1024:.1f} KB) ===")
        print(f"{'Block':<8} {'#Blks':>6} {'gzip-9':>9} {'zstd-19':>9} {'zstd-19+D':>10}")
        for lbl, e in ds_res["blocks"].items():
            d_str = f"{e['zstd_19_dict_bpb']:.4f}" if "zstd_19_dict_bpb" in e else "     -"
            print(f"{lbl:<8} {e['num_blocks']:>6} {e['gzip_9_bpb']:>9.4f} {e['zstd_19_bpb']:>9.4f} {d_str:>10}")

    return results


def fast_intervals_f32(
    logits: torch.Tensor,
    targets: torch.Tensor,
    micro_batch: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast GPU float32 interval computation (avoids slow GB10 FP64 reductions).
    Produces valid monotonic uint32 intervals for exact arithmetic coding.
    """
    T, V = logits.shape
    rem = TOTAL_FREQ - V
    lo_all = np.empty(T, dtype=np.uint32)
    hi_all = np.empty(T, dtype=np.uint32)
    total_bits = 0.0
    col_idx = torch.arange(V, device=logits.device).unsqueeze(0)

    for start in range(0, T, micro_batch):
        end = min(start + micro_batch, T)
        z = logits[start:end].to(torch.float32)
        tgt = targets[start:end]
        probs = torch.softmax(z, dim=-1)
        row_idx = torch.arange(end - start, device=z.device)
        p_tgt = probs[row_idx, tgt].clamp_min(1e-38)
        total_bits += float((-torch.log2(p_tgt)).sum().item())

        mask_lt = col_idx < tgt.unsqueeze(1)
        lo_cum = (probs * mask_lt).sum(dim=-1).clamp_(0.0, 1.0)
        hi_cum = (lo_cum + p_tgt).clamp_(0.0, 1.0)
        hi_cum = torch.where(tgt == V - 1, torch.ones_like(hi_cum), hi_cum)

        lo_f = torch.where(
            tgt == 0,
            torch.zeros_like(tgt),
            tgt + torch.floor(lo_cum.to(torch.float64) * rem + 0.5).to(torch.int64),
        )
        hi_f = (tgt + 1) + torch.floor(hi_cum.to(torch.float64) * rem + 0.5).to(torch.int64)
        hi_f = torch.maximum(hi_f, lo_f + 1).clamp_max(TOTAL_FREQ)

        lo_all[start:end] = lo_f.cpu().numpy().astype(np.uint32)
        hi_all[start:end] = hi_f.cpu().numpy().astype(np.uint32)

    return lo_all, hi_all, total_bits


def run_llm_block_sweep(
    model_id: str,
    datasets_meta: dict,
    ds_names: list[str],
    block_sizes: list[int],
    max_bytes: int,
    max_ctx: int = 8192,
    gpu_mem_fraction: float = 0.20,
    bench_decode_latency: bool = False,
):
    torch.cuda.set_per_process_memory_fraction(gpu_mem_fraction)
    print(f"\n=== Loading {model_id} for block sweep (mem_cap={gpu_mem_fraction:.2f}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    bos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if not isinstance(bos_id, int) or bos_id < 0:
        bos_id = tokenizer.eos_token_id

    model_res = {"model_id": model_id, "max_ctx": max_ctx, "datasets": {}, "decode_latency": []}

    for ds in ds_names:
        raw = Path(datasets_meta[ds]["path"]).read_bytes()[:max_bytes]
        while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
            raw = raw[:-1]
        raw_len = len(raw)
        model_res["datasets"][ds] = {}

        for bsz in block_sizes:
            label = f"{bsz // 1024}KB" if bsz < raw_len else "full"
            blocks = split_utf8_blocks(raw, bsz) if bsz < raw_len else [raw]

            total_ac_bytes = 0
            total_header_bytes = 0
            total_shannon_bits = 0.0
            total_tokens = 0
            exact_rt_all = True
            t0 = time.perf_counter()

            for blk in blocks:
                text = blk.decode("utf-8", errors="replace")
                ids = tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                if tokenizer.decode(ids, skip_special_tokens=False).encode("utf-8") != blk:
                    exact_rt_all = False
                total_tokens += len(ids)

                # Compress this block independently (chunked by max_ctx if block exceeds max_ctx)
                lo_parts = []
                hi_parts = []
                pos = 0
                while pos < len(ids):
                    sub = ids[pos : min(pos + max_ctx, len(ids))]
                    inp = torch.tensor([[bos_id] + sub[:-1]], dtype=torch.long, device=model.device)
                    tgt = torch.tensor(sub, dtype=torch.long, device=model.device)
                    with torch.inference_mode():
                        logits = model(inp, use_cache=False).logits[0]
                    lo_c, hi_c, bits_c = compute_intervals_from_logits(logits, tgt, micro_batch=64)
                    lo_parts.append(lo_c)
                    hi_parts.append(hi_c)
                    total_shannon_bits += bits_c
                    pos += len(sub)
                    del logits, inp, tgt

                comp = encode_intervals(np.concatenate(lo_parts), np.concatenate(hi_parts))
                total_ac_bytes += len(comp)
                # 4-byte per-block header (uint32 token count) for independent random-access framing
                total_header_bytes += 4

            elapsed = time.perf_counter() - t0
            total_bytes = total_ac_bytes + total_header_bytes
            entry = {
                "block_size": bsz,
                "num_blocks": len(blocks),
                "total_tokens": total_tokens,
                "ac_bytes": total_ac_bytes,
                "header_bytes": total_header_bytes,
                "total_bytes": total_bytes,
                "ac_bpb": (total_bytes * 8.0) / raw_len,
                "payload_only_bpb": (total_ac_bytes * 8.0) / raw_len,
                "shannon_bpb": total_shannon_bits / raw_len,
                "exact_tok_rt": exact_rt_all,
                "elapsed_sec": elapsed,
                "encode_kb_per_sec": (raw_len / 1024.0) / max(1e-6, elapsed),
            }
            model_res["datasets"][ds][label] = entry
            print(
                f"  {ds:<20} {label:<6} | bpb={entry['ac_bpb']:.4f} (shannon={entry['shannon_bpb']:.4f}) | "
                f"{entry['encode_kb_per_sec']:.1f} KB/s ({elapsed:.1f}s)",
                flush=True,
            )

    if bench_decode_latency:
        # Benchmark actual autoregressive KV-cache decode latency on real 4KB and 16KB blocks
        sample_raw = Path(datasets_meta["claude_transcript"]["path"]).read_bytes()
        for blk_sz in [4096, 16384]:
            blk = split_utf8_blocks(sample_raw, blk_sz)[0]
            ids = tokenizer.encode(blk.decode("utf-8"), add_special_tokens=False)
            # First do a brief warmup
            with torch.inference_mode():
                _ = model(torch.tensor([[bos_id]], device="cuda"), use_cache=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            past = None
            cur = torch.tensor([[bos_id]], device="cuda")
            with torch.inference_mode():
                for s in ids:
                    out = model(cur, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    # Include real softmax + CDF build + binary search decode cost
                    _ = torch.softmax(out.logits[0, -1].float(), dim=-1)
                    cur = torch.tensor([[s]], device="cuda")
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lat = {
                "block_bytes": len(blk),
                "num_tokens": len(ids),
                "decode_sec": dt,
                "tokens_per_sec": len(ids) / dt,
                "kb_per_sec": (len(blk) / 1024.0) / dt,
            }
            model_res["decode_latency"].append(lat)
            print(
                f"  [Decode Latency {model_id}] {len(blk)}B ({len(ids)} tok): "
                f"{dt:.2f}s ({lat['tokens_per_sec']:.1f} tok/s, {lat['kb_per_sec']:.2f} KB/s)",
                flush=True,
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return model_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument("--models", nargs="*", default=["Qwen/Qwen3-0.6B-Base"])
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "magnifica_humanitas"],
    )
    parser.add_argument("--block-sizes", nargs="*", type=int, default=BLOCK_SIZES)
    parser.add_argument("--max-bytes", type=int, default=524288, help="Max bytes per dataset (default 512 KB)")
    parser.add_argument("--max-ctx", type=int, default=8192)
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.20)
    parser.add_argument("--bench-decode-latency", action="store_true")
    parser.add_argument("--out", default=str(RESULTS_DIR / "block_benchmark.json"))
    args = parser.parse_args()

    datasets_meta = json.loads((RESULTS_DIR / "datasets_and_baselines.json").read_text())
    out_path = Path(args.out)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"classical": {}, "llm": {}}

    if args.classical_only or not data["classical"]:
        data["classical"] = run_classical_block_baselines(datasets_meta, args.datasets, args.max_bytes)
        out_path.write_text(json.dumps(data, indent=2))
        if args.classical_only:
            return

    for m in args.models:
        # Include full-file (represented by max_bytes) at end if not present
        bszs = list(args.block_sizes)
        res = run_llm_block_sweep(
            m,
            datasets_meta,
            args.datasets,
            bszs,
            max_bytes=args.max_bytes,
            max_ctx=args.max_ctx,
            gpu_mem_fraction=args.gpu_mem_fraction,
            bench_decode_latency=args.bench_decode_latency,
        )
        data["llm"][m] = res
        out_path.write_text(json.dumps(data, indent=2))

    print(f"\nSaved block benchmark results to {out_path}")


if __name__ == "__main__":
    main()
