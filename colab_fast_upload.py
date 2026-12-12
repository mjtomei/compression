#!/home/matt/compression/.colab_venv/bin/python
"""Fast parallel chunked uploader for large checkpoints to Colab Jupyter /api/contents.

Works around Colab proxy's single-PUT body size limit (e.g. 32 MiB GFE limit) by:
  1. Probing chunk size (8 MiB -> 4 MiB -> 2 MiB -> 1 MiB) on chunk 0.
  2. Uploading remaining chunks in parallel using persistent TLS sessions.
  3. Retrying individual chunks with exponential backoff.
"""

import base64
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
from urllib.parse import quote

import requests


from colab_cli.state import StateStore


def load_session(session_name: str):
    s = StateStore().get(session_name)
    if s is None:
        raise KeyError(f"Session '{session_name}' not found in StateStore")
    return s.url.rstrip("/"), s.token


def put_chunk(http: requests.Session, base_url: str, token: str, remote_path: str, raw_bytes: bytes, timeout: float = 120.0):
    quoted_path = quote(remote_path.strip("/"), safe="/")
    url = f"{base_url}/api/contents/{quoted_path}"
    params = {"authuser": "0", "colab-runtime-proxy-token": token}
    payload = {
        "name": os.path.basename(remote_path),
        "path": remote_path,
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw_bytes).decode("ascii"),
        "chunk": 1,
    }
    resp = http.put(url, params=params, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <session_name> <local_file> <remote_part_dir>", file=sys.stderr)
        sys.exit(2)

    session_name, local_file, remote_dir = sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/")
    base_url, token = load_session(session_name)
    total_bytes = os.path.getsize(local_file)

    # Compute SHA-256 up front
    h = hashlib.sha256()
    with open(local_file, "rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    sha256_hex = h.hexdigest()

    # Probe safe chunk size on part_00000
    chunk_size = None
    probe_http = requests.Session()
    for candidate_mb in (8, 4, 2, 1):
        cand_bytes = candidate_mb * 1024 * 1024
        with open(local_file, "rb") as f:
            first_buf = f.read(cand_bytes)
        try:
            t0 = time.time()
            put_chunk(probe_http, base_url, token, f"{remote_dir}/part_00000", first_buf, timeout=45.0)
            dt = time.time() - t0
            chunk_size = cand_bytes
            print(
                f"[fast-upload] Probed chunk_size={candidate_mb} MiB OK ({len(first_buf)/1e6:.2f} MB in {dt:.1f}s = {len(first_buf)/1e6/max(dt,1e-3):.2f} MB/s)",
                flush=True,
            )
            break
        except Exception as e:
            print(f"[fast-upload] Probe {candidate_mb} MiB failed ({type(e).__name__}: {e}); trying smaller...", flush=True)
            time.sleep(2.0)

    if chunk_size is None:
        print("[fast-upload] ERROR: Even 1 MiB chunk upload failed!", file=sys.stderr)
        sys.exit(1)

    n_chunks = (total_bytes + chunk_size - 1) // chunk_size
    print(
        f"[fast-upload] Uploading {local_file} ({total_bytes/1e9:.2f} GB, sha256={sha256_hex[:12]}) in {n_chunks} chunks of {chunk_size//(1024*1024)} MiB (6 workers)...",
        flush=True,
    )

    tls = threading.local()

    def get_http():
        if not hasattr(tls, "http"):
            tls.http = requests.Session()
        return tls.http

    t_start = time.time()
    done_lock = threading.Lock()
    done_count = [1]  # part_00000 already uploaded
    done_bytes = [min(chunk_size, total_bytes)]
    last_log_pct = [0]

    def upload_idx(idx: int):
        offset = idx * chunk_size
        with open(local_file, "rb") as f:
            f.seek(offset)
            buf = f.read(chunk_size)
        rpath = f"{remote_dir}/part_{idx:05d}"
        last_err = None
        for attempt in range(1, 6):
            try:
                put_chunk(get_http(), base_url, token, rpath, buf, timeout=60.0)
                with done_lock:
                    done_count[0] += 1
                    done_bytes[0] += len(buf)
                    pct = int(100 * done_count[0] / n_chunks)
                    if pct >= last_log_pct[0] + 10 or done_count[0] == n_chunks:
                        last_log_pct[0] = (pct // 10) * 10
                        dt = time.time() - t_start
                        rate = done_bytes[0] / 1e6 / max(dt, 1e-3)
                        print(
                            f"[fast-upload] {done_count[0]}/{n_chunks} chunks ({pct}%) | {done_bytes[0]/1e9:.2f}/{total_bytes/1e9:.2f} GB | {rate:.2f} MB/s | {dt:.0f}s",
                            flush=True,
                        )
                return
            except Exception as e:
                last_err = e
                # Reset thread's HTTP session on SSL/connection error
                tls.http = requests.Session()
                time.sleep(min(2.0 * attempt, 10.0))
        raise RuntimeError(f"Chunk {idx} failed after 5 retries: {last_err}")

    if n_chunks > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(upload_idx, i) for i in range(1, n_chunks)]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    print(f"FAST_UPLOAD_DONE chunks={n_chunks} sha256={sha256_hex}", flush=True)


if __name__ == "__main__":
    main()
