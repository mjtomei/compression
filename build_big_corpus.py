#!/usr/bin/env python3
"""Assemble a ~200 MB strictly disjoint multi-domain training corpus on CPU
(zero overlap with any evaluated test files in /home/matt/compression/data/).
"""
import glob
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from prepare_datasets import extract_claude_transcript

DATA_DIR = Path("/home/matt/compression/data")
OUT_PATH = DATA_DIR / "_fpga_big_train_200mb.bin"

# Strictly exclude EVERY file used in our held-out evaluation suite
EXCLUDED_BASENAMES = set(os.environ.get("EXCLUDED_EVAL_FILES", "").split(":")) | {
    "Pope Leo XIV - Magnifica Humanitas.pdf",
    "tar",
    "sqlite3",
}


def take_bytes(parts: list[bytes], limit: int) -> bytes:
    buf = bytearray()
    for b in parts:
        need = limit - len(buf)
        if need <= 0:
            break
        buf.extend(b[:need])
    return bytes(buf)


def build():
    sections = {}

    # 1. Held-out Claude raw JSONL (~35 MB)
    claude_all = []
    for p in glob.glob("/home/matt/.claude/projects/*/*.jsonl"):
        bn = os.path.basename(p)
        if bn in EXCLUDED_BASENAMES:
            continue
        sz = os.path.getsize(p)
        if 150_000 <= sz <= 4_000_000:
            claude_all.append(p)
    claude_all.sort(key=os.path.getmtime, reverse=True)

    raw_c = bytearray()
    for p in claude_all[:60]:
        if len(raw_c) >= 35_000_000:
            break
        raw_c.extend(Path(p).read_bytes()[:1_200_000])
    sections["claude_raw_jsonl"] = bytes(raw_c[:35_000_000])

    # 2. Held-out Claude extracted transcripts (~30 MB from DIFFERENT sessions)
    txt_c = extract_claude_transcript(claude_all[60:220], 30_000_000).encode("utf-8")
    sections["claude_transcript"] = txt_c

    # 3. Held-out Codex raw JSONL (~20 MB)
    codex_raw = bytearray()
    for p in sorted(glob.glob("/home/matt/.codex/sessions/**/*.jsonl", recursive=True), key=os.path.getmtime, reverse=True):
        if os.path.basename(p) in EXCLUDED_BASENAMES:
            continue
        sz = os.path.getsize(p)
        if sz >= 100_000:
            codex_raw.extend(Path(p).read_bytes()[:2_000_000])
        if len(codex_raw) >= 20_000_000:
            break
    sections["codex_raw_jsonl"] = bytes(codex_raw[:20_000_000])

    # 4. Held-out Antigravity JSONL (~4 MB, excluding 9f3987d1 & current session)
    agy_raw = bytearray()
    for p in glob.glob("/home/matt/.gemini/antigravity-cli/brain/**/.system_generated/logs/transcript.jsonl", recursive=True):
        if any(ex in p for ex in ("9f3987d1", "d5daa29e", "c4e66a27", "96cd9763")):
            continue
        agy_raw.extend(Path(p).read_bytes())
        if len(agy_raw) >= 4_000_000:
            break
    sections["agy_raw_jsonl"] = bytes(agy_raw[:4_000_000])

    # 5. Held-out Source Code (~30 MB: Python stdlib + /usr/include C headers + llama.cpp C++!)
    code_buf = bytearray()
    code_globs = [
        "/usr/lib/python3.12/**/*.py",
        "/usr/include/**/*.h",
        "/home/matt/llama.cpp/src/**/*.cpp",
        "/home/matt/llama.cpp/ggml/src/**/*.c",
    ]
    for g in code_globs:
        for p in sorted(glob.glob(g, recursive=True)):
            if len(code_buf) >= 30_000_000:
                break
            try:
                sz = os.path.getsize(p)
                if 500 <= sz <= 200_000:
                    code_buf.extend(Path(p).read_bytes())
            except Exception:
                pass
    sections["source_code"] = bytes(code_buf[:30_000_000])

    # 6. Held-out English Prose (~25 MB from local library PDFs/MDs, excluding Magnifica!)
    prose_buf = bytearray()
    lib_dir = Path(os.environ.get("PROSE_LIB_DIR", "data/sources/library"))
    moby = lib_dir / "moby_dick.md"
    if moby.exists():
        prose_buf.extend(moby.read_bytes())
    pdfs = sorted(glob.glob(str(lib_dir / "*.pdf")), key=os.path.getsize, reverse=True)
    for pdf in pdfs:
        if len(prose_buf) >= 25_000_000:
            break
        if os.path.basename(pdf) in EXCLUDED_BASENAMES or "Magnifica" in pdf:
            continue
        try:
            txt = subprocess.check_output(["pdftotext", pdf, "-"], timeout=15, stderr=subprocess.DEVNULL)
            prose_buf.extend(txt)
        except Exception:
            pass
    sections["english_prose"] = bytes(prose_buf[:25_000_000])

    # 7. Held-out ARM64 ELF binaries (~30 MB from /usr/bin and /usr/lib, excluding tar & sqlite3)
    elf_buf = bytearray()
    elf_candidates = ["/usr/bin/python3.12", "/usr/bin/git", "/usr/bin/zstd", "/usr/bin/gcc-13", "/usr/bin/g++-13", "/usr/bin/ld.bfd", "/usr/bin/as", "/usr/bin/openssl", "/usr/bin/curl"]
    elf_candidates += sorted(glob.glob("/usr/lib/aarch64-linux-gnu/lib*.so.*"))[:30]
    for p in elf_candidates:
        if len(elf_buf) >= 30_000_000:
            break
        bn = os.path.basename(p)
        if bn in EXCLUDED_BASENAMES or not os.path.isfile(p):
            continue
        try:
            elf_buf.extend(Path(p).read_bytes()[:3_000_000])
        except Exception:
            pass
    sections["arm64_elf"] = bytes(elf_buf[:30_000_000])

    # 8. Held-out SQLite B-tree DBs (~10 MB, distinct schemas/data from test sqlite_db.bin)
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "train.db"
        con = sqlite3.connect(str(db_p))
        cur = con.cursor()
        cur.execute("PRAGMA page_size = 4096;")
        cur.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, category TEXT, ts REAL, score REAL, words INTEGER, body TEXT)")
        cur.execute("CREATE INDEX idx_cat_ts ON docs(category, ts)")
        rng = np.random.default_rng(999)
        prose_lines = sections["english_prose"].decode("utf-8", errors="replace").splitlines()
        cats = ["paper", "code", "log", "note", "spec", "doc"]
        rows = []
        ts = 1700000000.0
        for i in range(60_000):
            ts += float(rng.exponential(10.0))
            body = prose_lines[i % max(1, len(prose_lines))][:140]
            rows.append((i + 1, cats[i % len(cats)], round(ts, 2), round(float(rng.normal(0.5, 0.2)), 4), int(rng.integers(5, 500)), body))
        cur.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        con.close()
        sections["sqlite_btree"] = db_p.read_bytes()[:10_000_000]

    # 9. Held-out Raw 8-bit Smooth Images (~8 MB, diverse random procedural textures/edges/noise)
    img_buf = bytearray()
    rng_i = np.random.default_rng(2026)
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    for k in range(128):
        fx = float(rng_i.uniform(10.0, 80.0))
        fy = float(rng_i.uniform(10.0, 80.0))
        ph = float(rng_i.uniform(0.0, 6.28))
        noise_std = float(rng_i.uniform(0.5, 5.0))
        cx, cy = float(rng_i.uniform(40, 210)), float(rng_i.uniform(40, 210))
        sig = float(rng_i.uniform(20, 80))
        f = (
            128.0
            + float(rng_i.uniform(20, 60)) * np.sin(x / fx + ph) * np.cos(y / fy)
            + float(rng_i.uniform(-50, 50)) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig**2))
            + float(rng_i.uniform(-25, 25)) * ((x > cx - 40) & (x < cx + 40) & (y > cy - 30) & (y < cy + 30)).astype(np.float32)
            + rng_i.normal(0.0, noise_std, size=(256, 256))
        )
        img_buf.extend(np.clip(np.round(f), 0, 255).astype(np.uint8).tobytes())
    sections["raw_images"] = bytes(img_buf[:8_000_000])

    # 10. Held-out Raw BF16 Weights (~8 MB from a DIFFERENT offset/model: Qwen3-1.7B-Base!)
    wt_glob = glob.glob("/home/matt/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base/snapshots/*/model.safetensors")
    if wt_glob:
        with open(wt_glob[0], "rb") as f:
            f.seek(20_000_000)
            sections["raw_bf16_weights"] = f.read(8_000_000)

    # Shuffle at 4 KB block granularity so every training batch sees balanced multi-domain blocks!
    all_blocks = []
    print("=== Disjoint Multi-Domain Corpus Breakdown ===")
    for k, b in sections.items():
        n_blk = len(b) // 4096
        print(f"  {k:<20}: {len(b)/1e6:6.2f} MB ({n_blk:5d} x 4KB blocks)")
        for i in range(n_blk):
            all_blocks.append(b[i * 4096 : (i + 1) * 4096])

    rng_s = np.random.default_rng(1337)
    order = rng_s.permutation(len(all_blocks))
    with open(OUT_PATH, "wb") as f:
        for idx in order:
            f.write(all_blocks[idx])
    print(f"\nWrote {len(all_blocks)*4096/1e6:.2f} MB ({len(all_blocks)} shuffled 4KB blocks) to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    build()
