#!/usr/bin/env python3
"""Benchmark official thinkingmachines/Inkling-2-Mini (NVFP4, the ox checkpoint)
for offline compression (exact bits-per-byte via vLLM prompt_logprobs).

Safety brakes matching ~/bench/inkling-2-mini-20261121/serve.sh + memguard.sh:
  1. --gpu-memory-utilization 0.23 (~27.5 GiB ceiling on 119.7 GiB GB10)
  2. --max-model-len 4096 --enforce-eager (skips ~2.4 GiB CUDA graph capture, minimal KV)
  3. Live MemAvailable watchdog thread kills container if host MemAvailable < 10 GiB.
  4. Container always torn down in finally block.
"""
import argparse
import json
import math
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from block_benchmark import split_utf8_blocks

RESULTS_DIR = Path("/home/matt/compression/results")
CONTAINER_NAME = "inkling-compression-bench"
IMAGE = "vllm/vllm-openai:inkling-2-mini"
PORT = 30019


def get_mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def stop_container():
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_vllm(util: float = 0.23, max_len: int = 4096):
    avail = get_mem_available_gib()
    print(f"[Inkling vLLM] Host MemAvailable before start: {avail:.1f} GiB", flush=True)
    if avail < 26.0:
        raise RuntimeError(f"Insufficient host MemAvailable ({avail:.1f} GiB < 26 GiB floor) — refusing to start Inkling-2-Mini.")
    stop_container()
    cmd = [
        "docker", "run", "-d", "--rm",
        "--name", CONTAINER_NAME,
        "--gpus", "all", "--privileged", "--ipc=host",
        "--memory=30g", "--memory-swap=30g",
        "--shm-size=2g",
        "-p", f"127.0.0.1:{PORT}:8000",
        "-v", f"{Path.home()}/.cache/huggingface:/root/.cache/huggingface",
        "-v", f"{Path.home()}/.cache/vllm:/root/.cache/vllm",
        "-e", "HF_HUB_OFFLINE=1",
        IMAGE,
        "--model", "thinkingmachines/Inkling-2-Mini",
        "--served-model-name", "inkling-2-mini",
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", str(util),
        "--kv-cache-memory", "4294967296",
        "--max-model-len", str(max_len),
        "--enforce-eager",
        "--disable-flashinfer-autotune",
        "--max-num-seqs", "4",
        "--disable-log-requests",
    ]
    subprocess.run(cmd, check=True)


def wait_for_health(timeout_s: int = 600):
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{PORT}/health"
    last_log = 0.0
    while time.perf_counter() - t0 < timeout_s:
        chk = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME], capture_output=True, text=True)
        if chk.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "60", CONTAINER_NAME], capture_output=True, text=True)
            raise RuntimeError(f"vLLM container exited early:\n{logs.stdout}\n{logs.stderr}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    print(f"[Inkling vLLM] Ready in {time.perf_counter()-t0:.1f}s (MemAvailable={get_mem_available_gib():.1f} GiB)", flush=True)
                    return
        except Exception:
            pass
        now = time.perf_counter() - t0
        if now - last_log >= 45.0:
            last_log = now
            tail = subprocess.run(["docker", "logs", "--tail", "3", CONTAINER_NAME], capture_output=True, text=True)
            msg = (tail.stdout + tail.stderr).strip().replace("\n", " | ")
            print(f"[Inkling vLLM] waiting {now:.0f}s (MemAvail={get_mem_available_gib():.1f} GiB): {msg[-220:]}", flush=True)
        time.sleep(2)
    logs = subprocess.run(["docker", "logs", "--tail", "50", CONTAINER_NAME], capture_output=True, text=True)
    raise TimeoutError(f"Timed out waiting for Inkling vLLM health endpoint:\n{logs.stdout}\n{logs.stderr}")


def score_chunk_vllm(text: str) -> tuple[float, int]:
    """Send one chunk to vLLM /v1/completions with prompt_logprobs=1 and return (total_bits, n_scored_tokens)."""
    payload = {
        "model": "inkling-2-mini",
        "prompt": text,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 1,
        "prompt_logprobs": 1,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # vLLM returns prompt_logprobs either at choice["prompt_logprobs"] or inside choice["logprobs"]["token_logprobs"]
    choice = data["choices"][0]
    bits = 0.0
    scored = 0

    plp = choice.get("prompt_logprobs")
    if isinstance(plp, list) and plp:
        for entry in plp:
            if not entry or not isinstance(entry, dict):
                continue
            # entry maps token_id -> {"logprob": ..., "rank": ..., "decoded_token": ...}
            # pick the actual prompt token (if multiple, the one with logprob matching actual token; with prompt_logprobs=1,
            # vLLM returns the actual token plus top-1 if different — actual token has highest rank or is second)
            # Safer: use choice["logprobs"]["token_logprobs"] if echo=True populated it!
            pass

    lp_obj = choice.get("logprobs") or {}
    tok_lps = lp_obj.get("token_logprobs")
    if isinstance(tok_lps, list) and len(tok_lps) > 1:
        # Exclude the 1 generated completion token at the very end!
        prompt_tok_lps = tok_lps[:-1]
        for lp in prompt_tok_lps:
            if lp is not None:
                bits += -float(lp) / math.log(2.0)
                scored += 1
        return bits, scored

    # Fallback if prompt_logprobs list format was returned
    if isinstance(plp, list):
        for entry in plp:
            if isinstance(entry, dict) and entry:
                # When prompt_logprobs=1 and actual token != top1, vLLM puts 2 entries:
                # rank==1 is top1, rank>1 is the actual prompt token! If len==1, actual token IS rank 1.
                vals = list(entry.values())
                if len(vals) == 1:
                    chosen = vals[0]
                else:
                    # Pick the entry with larger rank (actual token)
                    chosen = max(vals, key=lambda d: d.get("rank", 1))
                bits += -float(chosen["logprob"]) / math.log(2.0)
                scored += 1
        return bits, scored

    raise RuntimeError(f"Unexpected vLLM logprobs response structure: {str(choice)[:500]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--util", type=float, default=0.23)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--chunk-bytes", type=int, default=6144, help="~2048 tokens per fixed chunk")
    parser.add_argument("--max-bytes", type=int, default=131072, help="128 KB per dataset (fast & clean)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "inkling_vllm_results.json"))
    args = parser.parse_args()

    stop_flag = threading.Event()
    tripped = {"reason": None}

    def watchdog():
        while not stop_flag.is_set():
            av = get_mem_available_gib()
            if av < 12.0:
                tripped["reason"] = f"MemAvailable dropped to {av:.1f} GiB < 12 GiB (90% util ceiling)"
                print(f"[WATCHDOG] {tripped['reason']} — killing {CONTAINER_NAME}!", flush=True)
                stop_container()
                break
            stop_flag.wait(1.0)

    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()

    datasets = {
        "magnifica_humanitas": "/home/matt/compression/data/magnifica_humanitas.txt",
        "claude_raw_jsonl": "/home/matt/compression/data/claude_raw.jsonl",
        "claude_transcript": "/home/matt/compression/data/claude_transcript.txt",
        "agy_raw_jsonl": "/home/matt/compression/data/agy_raw.jsonl",
        "source_code": "/home/matt/compression/data/source_code.txt",
    }

    out = {"model": "thinkingmachines/Inkling-2-Mini (NVFP4 vLLM)", "chunk_bytes": args.chunk_bytes, "datasets": {}}
    try:
        start_vllm(util=args.util, max_len=args.max_len)
        wait_for_health()

        # Quick sanity check on a short string first to confirm logprobs format
        b_test, n_test = score_chunk_vllm("The quick brown fox jumps over the lazy dog in a simple test.")
        print(f"[Sanity] test string: {n_test} scored tokens, {b_test:.2f} bits ({b_test/61:.3f} bpb)", flush=True)

        for name, p in datasets.items():
            raw = Path(p).read_bytes()[: args.max_bytes]
            while len(raw) > 0 and (raw[-1] & 0xC0) == 0x80:
                raw = raw[:-1]
            # Evaluate BOTH 4KB blocks (filesystem small block) and ~6KB (~2K tok) chunks
            out["datasets"][name] = {}
            for csz, lbl in [(4096, "4KB"), (args.chunk_bytes, "6KB_ctx2k")]:
                blocks = split_utf8_blocks(raw, csz)
                tot_bits = 0.0
                tot_toks = 0
                t0 = time.perf_counter()
                for blk in blocks:
                    b, nt = score_chunk_vllm(blk.decode("utf-8", errors="replace"))
                    tot_bits += b
                    tot_toks += nt
                dt = time.perf_counter() - t0
                # Include 4-byte/block framing overhead for apples-to-apples comparison
                bpb_shannon = tot_bits / len(raw)
                bpb_with_hdr = (tot_bits + len(blocks) * 32.0) / len(raw)
                out["datasets"][name][lbl] = {
                    "raw_bytes": len(raw),
                    "num_blocks": len(blocks),
                    "scored_tokens": tot_toks,
                    "shannon_bpb": bpb_shannon,
                    "est_ac_bpb": bpb_with_hdr,
                    "elapsed_sec": dt,
                    "kb_per_sec": (len(raw) / 1024.0) / max(1e-6, dt),
                }
                print(
                    f"  {name:<20} {lbl:<10} | bpb={bpb_with_hdr:.4f} (shannon={bpb_shannon:.4f}) | "
                    f"{tot_toks} tok | {dt:.1f}s",
                    flush=True,
                )
                Path(args.out).write_text(json.dumps(out, indent=2))
    finally:
        stop_flag.set()
        stop_container()
        print(f"[Inkling vLLM] Container stopped. MemAvailable={get_mem_available_gib():.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
