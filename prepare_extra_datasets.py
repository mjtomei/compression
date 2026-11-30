#!/usr/bin/env python3
"""Prepare the expanded filesystem benchmark datasets (pure source code,
ARM64 ELF binary, SQLite B-tree DB, uncompressed raw image/numeric binary,
and high-entropy incompressible control) + classical baselines (4KB, 16KB, full).
"""
import glob
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DATA_DIR = Path("/home/matt/compression/data")
RESULTS_DIR = Path("/home/matt/compression/results")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def build_source_code(target_bytes=524288) -> Path:
    """Concatenate real Python/TypeScript/C source files from local repos."""
    out = DATA_DIR / "source_code.txt"
    candidates = []
    code_roots = os.environ.get("CODE_CORPUS_ROOTS", str(Path(__file__).resolve().parent)).split(":")
    for root in code_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in ("node_modules", ".git", ".venv", "dist", "build", "__pycache__", "data")]
            for fn in sorted(filenames):
                if fn.endswith((".py", ".ts", ".tsx", ".c", ".h", ".rs", ".js")):
                    p = os.path.join(dirpath, fn)
                    if os.path.getsize(p) <= 80_000:
                        candidates.append(p)
    chunks = []
    total = 0
    for p in candidates:
        try:
            txt = Path(p).read_text(errors="strict")
        except Exception:
            continue
        block = f"\n// === FILE: {p} ===\n" + txt + "\n"
        b = len(block.encode("utf-8"))
        if total + b > target_bytes and total > 100_000:
            break
        chunks.append(block)
        total += b
    out.write_bytes("".join(chunks).encode("utf-8"))
    return out


def build_sqlite_db() -> Path:
    """Build a realistic ~350KB SQLite B-tree database populated from session metadata
    and real text/numeric records (4KB SQLite pages, binary B-tree headers, varints, indexes).
    """
    out = DATA_DIR / "sqlite_db.bin"
    if out.exists():
        out.unlink()
    con = sqlite3.connect(str(out))
    cur = con.cursor()
    cur.execute("PRAGMA page_size = 4096;")
    cur.execute(
        """CREATE TABLE events (
            id INTEGER PRIMARY KEY,
            ts REAL NOT NULL,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            tokens_in INTEGER,
            tokens_out INTEGER,
            latency_ms REAL,
            payload TEXT
        )"""
    )
    cur.execute("CREATE INDEX idx_session_ts ON events(session_id, ts);")
    cur.execute("CREATE INDEX idx_role ON events(role);")

    # Populate with real lines from claude_transcript + synthetic structured metrics
    lines = Path("/home/matt/compression/data/claude_transcript.txt").read_text(errors="replace").splitlines()
    rng = np.random.default_rng(123)
    rows = []
    sess_ids = [f"sess-{i:04d}-{rng.integers(100000,999999)}" for i in range(25)]
    roles = ["user", "assistant", "tool_use", "tool_result"]
    ts = 1795700000.0
    for i in range(1800):
        line = lines[i % len(lines)][:160]
        ts += float(rng.exponential(4.5))
        rows.append((
            i + 1,
            round(ts, 3),
            sess_ids[i % len(sess_ids)],
            roles[i % len(roles)],
            int(rng.integers(100, 12000)),
            int(rng.integers(10, 2000)),
            round(float(rng.gamma(2.0, 120.0)), 2),
            line,
        ))
    cur.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return out


def build_elf_binary() -> Path:
    """Copy real ARM64 ELF binary /usr/bin/tar (461 KB)."""
    out = DATA_DIR / "elf_tar.bin"
    shutil.copyfile("/usr/bin/tar", out)
    return out


def build_raw_media_binary() -> Path:
    """Generate a realistic 256 KB raw uncompressed 8-bit grayscale image (512x512 PGM)
    with smooth gradients, geometric edges, textures, and realistic sensor noise —
    plus also save a 256 KB slice of real BF16 neural network weights (from Qwen3-0.6B-Base).
    """
    # 1. Smooth realistic 512x512 raw 8-bit grayscale image (256 KB)
    img_out = DATA_DIR / "raw_image_512x512.bin"
    y, x = np.mgrid[0:512, 0:512].astype(np.float32)
    rng = np.random.default_rng(7)
    # Multi-scale smooth landscape + geometric shapes + subtle sensor noise
    field = (
        128.0
        + 45.0 * np.sin(x / 40.0) * np.cos(y / 55.0)
        + 30.0 * np.exp(-((x - 180.0) ** 2 + (y - 220.0) ** 2) / (2 * 85.0**2))
        - 35.0 * np.exp(-((x - 360.0) ** 2 + (y - 310.0) ** 2) / (2 * 60.0**2))
        + 15.0 * ((x > 100) & (x < 260) & (y > 300) & (y < 430)).astype(np.float32)
        + rng.normal(0.0, 2.0, size=(512, 512))
    )
    img = np.clip(np.round(field), 0, 255).astype(np.uint8)
    img_out.write_bytes(img.tobytes())

    # 2. Raw BF16 neural network weights slice (256 KB from local Qwen3-0.6B-Base safetensors)
    wt_out = DATA_DIR / "raw_bf16_weights.bin"
    sf_glob = glob.glob("/home/matt/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/model.safetensors")
    if sf_glob:
        with open(sf_glob[0], "rb") as f:
            f.seek(1_048_576)  # skip safetensors header, read pure bf16 weight tensor bytes
            wt_out.write_bytes(f.read(262144))
    return img_out, wt_out


def build_high_entropy_control() -> Path:
    """256 KB already-compressed zstd stream (incompressible high-entropy control)."""
    out = DATA_DIR / "high_entropy_zst.bin"
    src = Path("/home/matt/compression/data/claude_raw.jsonl").read_bytes()
    zst = subprocess.check_output(["zstd", "-19", "-c", "-q"], input=src)
    # Repeat with different salts/seeds if < 256KB, or take first 256KB of compressed claude_raw + agy_raw
    if len(zst) < 262144:
        src2 = Path("/home/matt/compression/data/agy_raw.jsonl").read_bytes()
        zst += subprocess.check_output(["zstd", "-19", "-c", "-q"], input=src2)
    out.write_bytes(zst[:262144])
    return out


def eval_classical(path: Path, max_bytes: int = 262144):
    raw = path.read_bytes()[:max_bytes]
    raw_len = len(raw)
    res = {"path": str(path), "total_file_bytes": path.stat().st_size, "eval_bytes": raw_len}
    for bsz, lbl in [(4096, "4KB"), (16384, "16KB"), (raw_len, "full")]:
        blks = [raw[i : i + bsz] for i in range(0, raw_len, bsz)] if bsz < raw_len else [raw]
        gz = sum(len(subprocess.check_output(["gzip", "-9", "-c"], input=b)) for b in blks)
        zs = sum(len(subprocess.check_output(["zstd", "-19", "-c", "-q"], input=b)) for b in blks)
        res[lbl] = {
            "num_blocks": len(blks),
            "gzip_9_bpb": gz * 8.0 / raw_len,
            "zstd_19_bpb": zs * 8.0 / raw_len,
        }
    return res


def main():
    p_code = build_source_code()
    p_db = build_sqlite_db()
    p_elf = build_elf_binary()
    p_img, p_wt = build_raw_media_binary()
    p_ent = build_high_entropy_control()

    items = {
        "source_code": (p_code, "text"),
        "sqlite_db": (p_db, "binary"),
        "elf_tar": (p_elf, "binary"),
        "raw_image_512": (p_img, "binary"),
        "raw_bf16_weights": (p_wt, "binary"),
        "high_entropy_zst": (p_ent, "binary_incompressible"),
    }

    out = {}
    print(f"{'Dataset':<18} {'Kind':<20} {'EvalKB':>7} {'4KB zstd':>9} {'16KB zstd':>10} {'Full zstd':>10} {'Full gzip':>10}")
    print("-" * 88)
    for name, (path, kind) in items.items():
        if not path.exists():
            continue
        r = eval_classical(path)
        r["kind"] = kind
        out[name] = r
        print(
            f"{name:<18} {kind:<20} {r['eval_bytes']/1024:>7.1f} "
            f"{r['4KB']['zstd_19_bpb']:>9.4f} {r['16KB']['zstd_19_bpb']:>10.4f} "
            f"{r['full']['zstd_19_bpb']:>10.4f} {r['full']['gzip_9_bpb']:>10.4f}"
        )

    out_path = RESULTS_DIR / "extra_datasets_baselines.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
